# Universal AI Reel Studio

A local-first, hardware-conscious, genre-agnostic AI short-form video editing engine that turns raw multi-clip local footage into publish-ready **1080 × 1920 (9:16)** **Instagram Reels** and **YouTube Shorts**.

Developed on **Windows 11**, the only tested platform (Intel Core i5 4C/8T, 16 GB RAM, NVIDIA GTX 1650 4 GB). It expects the fonts that ship with Windows in `C:/Windows/Fonts`. NVENC is used when it works, with a CPU (`libx264`) fallback. Linux and macOS are untested.

---

## Key Features

- **Non-Destructive Ingestion & Permitted URL Download:** Recursively discovers supported video/audio formats in `raw footage/` (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`) with fast SHA-256 fingerprinting, plus explicit-permission HTTPS downloading via `yt-dlp` (`ingest-url`) with SSRF protection. Original files are read-only and never modified or deleted.
- **Reference-Based Single-Reel Creative Intelligence (Default):** Independently scans visual/video examples in `references/` and curates **one** perfected, high-coherence `1080 × 1920` story (`requested_reels=1` default, shared across Instagram Reels and YouTube Shorts) rather than spreading clips across five weaker edits. Watermarks, logos, and copyrighted audio are never cloned.
- **Media & Visual Intelligence:** FFprobe stream/rotation normalization, 540p analysis proxy generation (`processing/proxies/`), PySceneDetect shot boundaries, OpenCV sharpness/exposure/motion/camera-movement scoring, `wide`/`medium`/`close_up`/`detail` shot-scale estimation, foreground obstruction detection, dHash near-duplicate detection, and face/saliency 9:16 crop centering (face detection has not been verified on real footage).
- **Audio Intelligence:** 16 kHz mono WAV extraction, DSP loudness/clipping/SNR/silence analysis, onset BPM & beat grid estimation, acoustic event tagging (`speech`, `music`, `silence`, `laughter`, `engine_sound`, `high_energy`), and local `faster-whisper` (`ctranslate2` INT8 CPU) transcription with word-level timestamps and explicit RAM release.
- **Extensible Genre Detection:** Multi-label classification across 9 core genres (`cinematic`, `motovlogging`, `travel`, `sports`, `vlog`, `educational`, `comedy`, `product_beauty`, `podcast_interview`) plus `mixed` and runtime YAML drop-ins in `config/genres/` without code edits.
- **Narrative & Feasibility Planning:** Identifies story roles (`hook`, `context`, `development`, `climax`, `payoff`), preserves chronology, clusters duplicate retakes, scores moments across 6 calibratable criteria (`config/scoring_defaults.yaml`), and recommends a realistic Reel count instead of padding repetitive cuts.
- **AI Creative Director & Reusable Graphics:** Emits strict Pydantic-validated `EditDecisionPlan` JSON (never arbitrary shell commands). Generates safe-zone-compliant Pillow/SVG overlays (`kinetic_title`, `lower_third`, `callout`, verified-only `location_card` and `scoreboard`, `data_card`, `product_callout`, `cta_card`), highlighted ASS captions, synthesized local SFX cues, and a dashboard Three.js procedural mood backdrop preview. Optional `google-genai` refinement is strictly opt-in with explicit consent + `GEMINI_API_KEY` (not verified against the real service).
- **Curated Trend Library:** Curated `config/trends/trends_catalog.json` tracking source URLs, observation dates, freshness (`fresh`, `aging`, `stale`), and license safety (zero embedded commercial tracks).
- **Iterative Atomic Rendering, Technical + Creative QC & Resolve FCPXML:** Sequential FFmpeg rendering (`h264_nvenc` probed at runtime with automatic `libx264` fallback) into isolated per-project `export/<project_id>/` subfolders (`reels/`, `shorts/`, `previews/`, `thumbnails/`, `reports/`, `creative_reports/`, `revisions/rev_<N>/`), separated 12-point Technical QC and 12-dimension Creative QC (`<= 3` bounded iterative revision cycles), storyboard contact sheets, and DaVinci Resolve `.fcpxml` timeline exports.
- **Manual Approval, Revision & Crash Recovery:** SQLite WAL persistence resumes interrupted jobs cleanly, supports revision re-renders, and calibrates creator preferences from approvals, rejections, and revisions.

---

## Project Structure

```
universal-reel-studio/
├── raw footage/          # Original video/audio recordings in nested folders (never modified or deleted)
├── references/           # Reference videos, images, typography/color inspiration (supports subfolders)
├── export/<project_id>/  # Isolated per-project deliverables:
│   ├── reels/            # Final 1080×1920 Instagram Reel
│   ├── shorts/           # Final 1080×1920 YouTube Short (shared perfected edit by default)
│   ├── previews/         # Lightweight 540×960 browser preview MP4
│   ├── thumbnails/       # Generated cover thumbnail
│   ├── reports/          # Project QC & engineering JSON/Markdown reports
│   ├── creative_reports/ # Reference analysis, breakdown, comparison, EDL & Creative Reports
│   └── revisions/rev_<N>/# Preserved historical MP4s, storyboards, EDLs & Resolve .fcpxml timelines
├── app/                  # FastAPI API, Typer CLI, SQLite WAL DB, Orchestrator, Security, Config & Migration
├── engine/               # Modular ingestion, reference intelligence, media/audio/genre/narrative/selection/planner/director/graphics/trends/rendering/QC
├── frontend/             # Optional React 19 + TypeScript + Vite + Three.js local review dashboard
├── config/               # Genre YAML profiles, scoring weights, trend catalog
├── assets/               # Generated local SFX pack
├── docs/                 # Architecture, design notes, decision records, test strategy
├── tests/                # Synthetic FFmpeg media factory, unit & V3 integration tests
├── processing/           # Proxies, temp audio/ASS/filter files (gitignored)
├── data/                 # SQLite WAL database & migration backups (gitignored)
└── logs/                 # Structured JSONL logs with secret redaction (gitignored)
```

*Migration note:* Legacy workspace folders (`input/`, `output/`, `templates/`) are safely migrated by `reel-studio migrate` with backups saved in `data/backups/`, while settings (`input_dir`, `output_dir`) and CLI arguments remain backward-compatible aliases (`raw footage/`, `export/`). Custom paths can be configured via `REEL_STUDIO_RAW_FOOTAGE_PATH`, `REEL_STUDIO_REFERENCES_PATH`, and `REEL_STUDIO_EXPORT_PATH`.

---

## Setup from Scratch (Windows 11, PowerShell)

**Prerequisites**

- **Python 3.12** (3.13 and later are rejected by `pyproject.toml`).
- **FFmpeg and FFprobe on `PATH`.** Use a full build (for example `winget install Gyan.FFmpeg`), then open a new terminal and check `ffmpeg -version` and `ffprobe -version`.
- **Node.js 20 or newer** with npm, only for the web dashboard.

**Install** (from the folder that contains `pyproject.toml`)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Keep the install editable (`-e`): the app finds `config/`, `assets/` and its working folders relative to the source tree.

OpenCV note: `scenedetect` depends on `opencv-python`, which shares the `cv2` folder with `opencv-python-headless`. OpenCV 5 has no face detector, so `pyproject.toml` holds both packages below 5. If you upgraded either by hand, rerun the install command in a fresh venv. Check with:

```powershell
.venv\Scripts\python.exe -c "import cv2; print(cv2.__version__, hasattr(cv2, 'CascadeClassifier'))"
```

It should print a 4.x version and `True`.

**Build the web dashboard** (optional)

```powershell
Set-Location frontend
npm ci
npm run build
Set-Location ..
```

The first transcription downloads the Whisper model into `.cache/` and needs a network connection.

## Usage

### Command line

Put your clips in `raw footage/` (created on first run, or create it yourself), and optional style examples in `references/`.

```powershell
# Inspect hardware, FFmpeg, and NVENC availability
.venv\Scripts\reel-studio.exe hardware

# Analyze footage and references (default: one reel)
.venv\Scripts\reel-studio.exe analyze
.venv\Scripts\reel-studio.exe analyze "C:\path\to\footage" --references-folder "C:\path\to\references" --requested-reels 1

# Download footage you have permission to use
.venv\Scripts\reel-studio.exe ingest-url "https://example.com/public-clip" --permitted --target raw_footage

# Run the whole pipeline
.venv\Scripts\reel-studio.exe generate --name "My Reel" --creator-name "Creator Name"

# List edit styles (pass one to generate with --style; the default is classic)
.venv\Scripts\reel-studio.exe styles

# Revise or approve (--preserve-timeline keeps the cuts)
.venv\Scripts\reel-studio.exe review <project_id> <reel_id> --revise "Refine opening hook" --hook-text "New Hook" --preserve-timeline
.venv\Scripts\reel-studio.exe review <project_id> <reel_id> --approve

# Only for older workspaces with input/ and output/ folders
.venv\Scripts\reel-studio.exe migrate
```

Run `.venv\Scripts\reel-studio.exe <command> --help` for all options.

### Web app

```powershell
.venv\Scripts\reel-studio.exe serve
```

Open http://127.0.0.1:8742/. The dashboard appears there once `npm run build` has been run (restart `serve` after the first build).

For frontend development, keep `serve` running and start Vite in a second terminal. It proxies `/api` to port 8742.

```powershell
Set-Location frontend
npm run dev     # http://127.0.0.1:5173/
```

---

## Automatic Beat-Locked Reels

No music is included: you supply the track and are responsible for the right to use it. Give `generate` your licensed track and the whole pipeline cuts to it on its own:

```powershell
.venv\Scripts\reel-studio.exe generate "raw footage" --name "My Reel" --duration 30 --music-file "C:\path\to\your-track.mp3" --music-licensed --exclude "*_test*"
```

When the track has a beat that can be measured:

- **The real grid is measured**: tempo to a fraction of a BPM, the first beat, sections and drops.
  Analysis stored by older versions is redone before planning.
- **The reel is planned in whole beats.** Every cut sits on a beat; the loudest clean camera hits
  (bat on ball) are pinned to beats, with a real-time lead-in and slow motion after the hit on
  50/60 fps clips; the music is placed so its drop lands on the strongest moment.
- **Sound**: camera sound stays on the hits and is muted or held low elsewhere; the music is never
  ducked. The mix is levelled to -14 LUFS with the true peak held under the limit.
- **Quality control measures the finished file**: every planned cut on the grid and the audible
  beat within 30 ms of it, or the rhythm check fails. It also reports how many of the planned cuts
  it found in the picture.
- **Revisions keep the grid.** The automatic repair step swaps a weak shot only for a take of
  exactly the same length; a "faster" or "slower" request re-cuts in beats; a new track at the
  same tempo is re-placed so its drop still lands on the key moment, while a track at another
  tempo drops the lock (regenerate to cut to the new track).

The classic planner is used instead, and the report and the command line say why, when no licensed
track is mixed in, the track has no steady beat or is too short, the reel is carried by speech, or
the footage cannot fill the beats.

`--duration` sets the target length in seconds. `--exclude` (repeatable) leaves files out by name
pattern, for clips that must not appear.

## Beat-Accurate Cuts (shot lists)

A cut can be written in **beats of the music** instead of seconds. Each shot says how many beats
it lasts and, optionally, which source moment (for example the bat-on-ball contact) must land on
which beat; in/out points and speed ramps are derived from that, so sync is exact by construction.

A shot list is a JSON file with a `shots` list; the fields are defined in
`engine/reel_planner/shotlist.py`. No example cuts are included. `auto-cut` builds one from your
footage and track and saves it as `config/cuts/<reel-id>.json`, which you can edit.

```powershell
# Build a beat-synced impact montage as an editable shot list
.venv\Scripts\reel-studio.exe auto-cut "C:\path\to\your-track.mp3" --reel-id auto_montage

# Render it (a hand-written shot list works the same way)
.venv\Scripts\reel-studio.exe render-plan "config/cuts/auto_montage.json"
```

`render-plan` reports what it measured on the finished file: integrated loudness and true peak,
colour tags, and how many detected cuts sit on the beat grid.

What the render path does:

- **HDR to SDR tone mapping** for HLG/PQ sources (iPhone footage), done at working resolution.
- **Two-stage rendering**: every shot is rendered once to a cached intermediate (revisions only
  re-render shots that changed), then assembled with frame-exact cut points.
- **Speed ramps** inside a shot, half-speed slow motion on 50/60 fps sources, reframing zooms.
  Retimed sound is re-aligned to the picture, so a hit after a slow-motion stretch stays in sync.
- **Sound-delay correction** (`sound_delay_ms` per shot): a bat filmed from 20 m away is heard
  about 60 ms after it is seen. Setting the delay plays that clip's sound earlier, so the
  crack lands on the same beat as the picture.
- **Music** cut in sample-accurately at any in-point, with fades; the mix is normalised to the
  target loudness and limited below the true-peak ceiling.
- **Titles** in designed styles (`impact`, `outline`, `minimal`, `tag`, `stamp`) with fades and an
  eased entrance.

Analysis that feeds it: a uniform beat grid with bar phase and section labels (intro, breakdown,
build-up, drop), and an impact detector for sharp transients such as bat on ball. Audio onsets are
candidates: for a hero moment, confirm the contact frame visually before pinning it to a beat.

## Running Tests & Quality Checks

```powershell
# Lint & static type check
.venv\Scripts\python.exe -m ruff check app engine tests
.venv\Scripts\python.exe -m mypy app engine

# Backend unit & integration tests (synthetic FFmpeg media; some downloader tests need network)
.venv\Scripts\python.exe -m pytest -v

# Frontend typecheck, Vitest & production build (after npm ci)
Set-Location frontend
npm run typecheck
npm test
npm run build
```

---

## Honest Scope & Limitations

- **Core Offline Mode:** Transcription (`faster-whisper` INT8 CPU), DSP audio analysis, scene detection, visual scoring, narrative planning, creative direction, graphics, rendering, and 12-point QC run locally without paid external APIs. The Whisper model is downloaded once, and `ingest-url` needs a network.
- **Optional Gemini API:** Disabled by default (`allow_external_ai=False`). Enabling it requires explicit consent (`--allow-external-ai`) and a `GEMINI_API_KEY` set in the process environment (a key placed only in `.env` is not read). It sends transcript text and title/hook/genre to Google. It has not been verified against the real service.
- **Face Detection:** Not verified on real footage; check crops before publishing.
- **Platforms:** Only Windows 11 has been tested.
- **Music Licensing:** Music is supplied by you. The engine ships no tracks and mixes one in only when you confirm usage rights. Without one, it exports camera audio and SFX with mood/BPM suggestions so you can add platform-licensed audio in Instagram or YouTube.
- **Preference Learning:** Approvals, rejections, and revisions calibrate transparent SQLite scoring weights and style preferences; no foundation model weights are retrained locally.
