# System Architecture (`docs/SYSTEM_ARCHITECTURE.md`)

**System:** Universal AI Reel Studio  
**Architecture Style:** Modular Hexagonal / Pipeline Architecture with Durable SQLite Checkpointing  

---

## 1. Hardware & Runtime Profile

Designed for a modest Windows machine:
- **CPU / RAM:** a 4-core laptop CPU and 16 GB RAM
- **GPU:** optional; an NVIDIA GPU with 4 GB VRAM is enough for NVENC encoding
- **FFmpeg:** installed separately, with `libx264`, `libass` and `libfreetype` (`h264_nvenc` optional)
- **Runtimes:** Python 3.12 and Node.js

### Architectural Consequences
1. **Workspace-local Caches:** `.venv`, `.cache/huggingface`, `processing/tmp`, `processing/proxies`, `data/`, `logs/`, and `output/` all live inside the repository folder.
2. **Sequential Stage Execution:** A single `PipelineOrchestrator` executes heavy stages strictly sequentially per job so Whisper (`ctranslate2` INT8 CPU), OpenCV frame analysis, and FFmpeg rendering never contend for RAM/VRAM.
3. **Runtime Capability Probing:** `HardwareProfile` probes `h264_nvenc` and `libx264` at startup with a 0.5s synthetic encode, selecting `h264_nvenc` only when verified and falling back cleanly to `libx264`.

---

## 2. High-Level Pipeline & Module Topology

```mermaid
flowchart TD
    UI["CLI / FastAPI (127.0.0.1) / React Studio UI"] --> Orch["Pipeline Orchestrator + SQLite WAL State Store"]
    Orch --> S1["1. Ingestion & Validation"]
    S1 --> S2["2. FFprobe Metadata & 540p Proxy Gen"]
    S2 --> S3["3. Media Intelligence (PySceneDetect + OpenCV)"]
    S3 --> S4["4. Audio Intelligence (FFmpeg PCM + Acoustic + Faster-Whisper)"]
    S4 --> S5["5. Genre Intelligence (Multi-Label + Override)"]
    S5 --> S6["6. Narrative & Highlight Detection"]
    S6 --> S7["7. Clip Selection & Reel Feasibility Planner"]
    S7 --> S8["8. AI Creative Director (Local + Optional Consented Gemini)"]
    S8 --> S9["9. Reusable Graphics & ASS Caption Engine"]
    S9 --> S10["10. FFmpeg Render Engine (NVENC / libx264)"]
    S10 --> S11["11. Technical QC (10 Checks) + Creative QC (12 Checks) + Storyboard"]
    S11 -->|"Weakness Found (<=3 cycles)"| S8
    S11 -->|"Clean / Cap Reached"| S12["12. Manual Preview, Revision Comparison & Approval Gate"]
    S12 -->|"Targeted Revision"| S8
    S12 -->|"Approve"| S13["13. Final Per-Project Export, Thumbnails, FCPXML, Reports & Calibration"]
```

---

## 3. Repository Structure

```
universal-reel-studio/
├── app/                          # Application orchestration, API, CLI, persistence, preferences
│   ├── api/                      # FastAPI routes, SSE/polling progress, localhost CORS
│   ├── cli/                      # Typer/Rich CLI entrypoints
│   ├── config/                   # Pydantic Settings, paths, hardware probing, logging
│   ├── db/                       # SQLite WAL engine, migrations, repositories
│   ├── models/                   # Pydantic V2 domain schemas & API DTOs
│   ├── orchestrator/             # Resumable 14-stage job runner, cancellation, retries
│   ├── preferences/              # Approval history & scoring weight calibration
│   └── security/                 # Path containment, filename/filter sanitization, consent checks
├── engine/                       # Pure, testable media & AI intelligence modules
│   ├── ingestion/                # Folder discovery, fingerprinting, validation
│   ├── media_intelligence/       # FFprobe, proxy builder, PySceneDetect, OpenCV vision/crop
│   ├── audio_intelligence/       # PCM extraction, VAD, acoustic events, BPM, Faster-Whisper
│   ├── genre_detection/          # Extensible genre registry & multi-label classifier
│   ├── narrative/                # Story arcs, cross-clip linking, duplicate detection
│   ├── clip_selection/           # Calibratable multi-factor candidate scorer
│   ├── reel_planner/             # Feasibility estimator & non-overlapping Reel allocation
│   ├── creative_director/        # Structured JSON EditDecisionPlan + optional Gemini adapter
│   ├── graphics/                 # Pillow/SVG motion graphics, ASS captions, safe-zone validator
│   ├── trends/                   # Local evidence-tracked trend library & freshness checker
│   ├── rendering/                # Deterministic FFmpeg filtergraph builder, storyboard extractor, FCPXML Resolve exporter
│   └── quality_control/          # 10-pt Technical QC + 12-factor Creative Quality Gate & surgical fix engine
├── frontend/                     # React + TypeScript + Vite local review & reference-comparison studio
├── config/                       # Default genre profiles, trend catalog, scoring defaults, brand presets
├── assets/                       # Generated SFX primitives
├── raw footage/                  # Original camera/audio inputs (read-only)
├── references/                   # Reference benchmark videos & images
├── export/<project_id>/          # reels/, shorts/, previews/, thumbnails/, reports/, creative_reports/, revisions/
├── processing/                   # Proxies, temp audio/overlays, job scratch (gitignored)
├── output/                       # Legacy alias mapped safely via migration to export/<project_id>/
├── data/                         # SQLite DB + user preference state (gitignored)
├── logs/                         # Structured JSONL logs (gitignored)
├── docs/                         # Architecture, design notes, ADRs, test strategy
└── tests/                        # Unit, integration, fixture media factory, API tests
```

---

## 4. Core Data Contracts (Decision vs Execution Boundary)

All cross-module communication uses strict Pydantic V2 schemas:

1. **`MediaAsset`**: `asset_id`, `source_path` (read-only), `sha256_prefix`, `media_type` (`video`/`audio`), `duration_sec`, `width`, `height`, `fps`, `codec_video`, `codec_audio`, `has_audio`, `proxy_path`, `metadata` (EXIF/GPS only if present and verified).
2. **`SceneSegment`**: `scene_id`, `asset_id`, `start_sec`, `end_sec`, `sharpness_score`, `exposure_score`, `motion_score`, `camera_motion_type`, `shot_scale` (`wide`/`medium`/`close_up`/`detail`), `is_obstructed`, `obstruction_ratio`, `subject_center_x`, `subject_center_y`, `visual_tags`, `perceptual_hash`.
3. **`AudioAnalysis`**: `asset_id`, `transcript_segments` (start, end, text, words[]), `acoustic_events` (`speech`, `music`, `silence`, `laughter`, `engine_rev`, `ambient`), `bpm_estimate`, `beat_timestamps`, `lufs`, `peak_db`, `clipping_count`, `snr_db`.
4. **`GenrePrediction`**: `scores: dict[str, float]`, `primary_genre`, `secondary_genres`, `manual_override: str | None`, `evidence: list[str]`.
5. **`NarrativeUnit` & `CandidateMoment`**: `unit_id`, `story_role` (`hook`/`context`/`development`/`climax`/`payoff`/`standalone`), `chronology_group`, `chronology_order`, `clip_spans`, `duplicate_group_id`, `feature_scores` (6 calibratable dimensions), `composite_score`.
6. **`FeasibilityReport`**: `requested_reels`, `recommended_reels`, `feasibility_status` (`full`/`reduced`/`insufficient`), `reasons: list[str]`, `usable_duration_sec`, `distinct_story_count`.
7. **`EditDecisionPlan`** (the strict AI-to-Renderer contract):
   - `reel_id`, `title`, `platform_targets`, `target_duration_sec`, `genre`, `style_preset`, `color_grade`, `pacing_bpm_sync`
   - `hook`: text, start_sec, visual_treatment, rationale
   - `timeline_segments`: ordered list of `{asset_id, source_in, source_out, speed, crop_center_x, crop_center_y, zoom_effect, transition_in, audio_gain_db, rationale}`
   - `captions`: style, font, safe_zone_margin, word-timed events
   - `graphics`: typed overlay primitives (`kinetic_title`, `lower_third`, `callout`, `location_card`, `scoreboard`, `data_card`, `product_callout`, `cta_card`) with verified-data enforcement
   - `sound_design`: ducking, local SFX cues, music_recommendation (`mood`, `bpm_range`, `license_status="user_supplied_or_platform_audio"`)
   - `export_profile`: `1080x1920`, `30fps` (or `60fps` if source >= 50fps), `h264`, `aac`.

---

## 5. Persistence & Crash Recovery (SQLite WAL)

Tables in `data/reel_studio.db`:
- `projects`: project config, source folder, consent flags (`allow_external_ai`), status.
- `jobs`: `job_id`, `project_id`, `status` (`queued`, `running`, `paused`, `cancelled`, `awaiting_approval`, `completed`, `failed`), `current_stage`, `progress_pct`, `cancel_requested`, `checkpoint_json`, `error_message`, timestamps.
- `media_assets`, `analysis_artifacts` (cached per `asset_id` + fingerprint so re-runs skip completed extraction!), `reel_plans`, `render_outputs`, `qc_reports`, `creative_qc_reports`, `revision_snapshots`, `review_decisions`, `creator_preferences`.

Crash recovery flow:
- On startup, any job left in `running` from an unexpected crash is transitioned to `paused` / recoverable state.
- Resuming reads `current_stage` + cached `analysis_artifacts` by `asset_id` fingerprint, cleans partial `.tmp.mp4` artifacts, and continues from the last committed checkpoint.

---

## 6. Security & Trust Boundaries

1. **Path Boundary Guard:** All folder/file operations resolve symlinks via `Path.resolve(strict=False)` and enforce allowlisted extensions; output/processing operations remain strictly inside workspace directories.
2. **Command Execution Guard:** FFmpeg/FFprobe run exclusively via `subprocess.run(argv_list, shell=False)` with validated typed arguments. Filtergraph text for `drawtext`/ASS escapes special characters safely and writes subtitles/scripts to controlled files rather than interpolating raw filenames into shell strings.
3. **LLM / External AI Guard:**
   - Optional Gemini calls (`google-genai`) only execute when `GEMINI_API_KEY` is present AND `project.allow_external_ai == True`.
   - Transcript/metadata inputs sent to Gemini are sanitized and framed inside strict data delimiters against indirect prompt injection.
   - Gemini outputs MUST pass Pydantic `EditDecisionPlan.model_validate_json()` (with max 3 repair retries) and deterministic path/timestamp bounds validation before ever touching the renderer.
4. **Localhost Binding:** FastAPI binds exclusively to `127.0.0.1` with explicit origin allowlist (`http://127.0.0.1:5173`, `http://localhost:5173`).
