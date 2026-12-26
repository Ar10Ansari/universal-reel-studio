# Test Strategy (`docs/TEST_STRATEGY.md`)

**Goal:** Guarantee correctness, real-media rendering integrity, hardware reliability, and security through test-driven development, Pytest, Vitest, and fresh verification evidence.

---

## 1. Testing Pyramid & Principles

1. **Test-First Discipline:** Write failing tests before implementing core logic in each phase (Red -> Green -> Refactor).
2. **Real Media over Mock Illusions:** Never mock `ffprobe` or `ffmpeg` for rendering and QC integration suites. Use a deterministic synthetic media factory (`tests/fixtures/media_factory.py`) backed by FFmpeg `lavfi` to produce real MP4/WAV test clips in `tmp_path`.
3. **External API Isolation:** Only external network adapters (optional Gemini API) are mocked in unit/integration tests; core local pipeline tests execute end-to-end locally with zero internet dependency.
4. **Honest Reporting:** Every phase gate records the exact command run, pass/fail counts, skipped markers (if any), and runtime observations.

---

## 2. Test Suites & Markers

Configured in `pyproject.toml`:
- **Unit Tests (`tests/unit/`):** Fast (`< 10s` total), no heavy media encoding. Covers Pydantic models, SQLite repository CRUD & WAL transactions, path security, scoring math, feasibility estimation, genre YAML loading, narrative sequencing/deduplication, trend TTL checks, safe-zone geometry, FFmpeg filtergraph string generation, and preference calibration.
- **Integration Tests (`tests/integration/`, `@pytest.mark.integration`):** Uses FFmpeg `media_factory` to generate real multi-clip raw footage folders (e.g., bright motion clip, calm talking/tone clip, black-frame defect clip, frozen-frame defect clip, clipped-audio clip) and exercises:
  - Media ingestion + original-file hash immutability check
  - FFprobe + proxy generation + PySceneDetect + OpenCV visual analysis
  - Audio extraction + acoustic analysis + beat detection (+ Faster-Whisper model verification when cached/available or mocked Whisper unit + real WAV verification)
  - Full Reel generation -> `1080x1920` `.mp4` render -> thumbnail extraction -> all 12 automated QC checks (verifying both passing clean renders and failing defect renders!)
  - FastAPI `TestClient` workflow: create project -> scan -> run -> review -> request revision -> re-render -> approve
  - Crash recovery simulation (killing/interrupting stage N and resuming cleanly)
- **Slow / Heavy Model Tests (`@pytest.mark.slow`):** Faster-Whisper actual transcription on real generated speech/audio fixture and NVENC vs `libx264` encoder comparison.
- **Frontend Tests (`frontend/` via Vitest):** Component rendering, API contract parsing, loading/error/empty states, safe-zone preview geometry, approval/revision form interactions.

---

## 3. Quality Control Verification Matrix

Every rendered Reel must pass automated tests verifying the QC engine accurately detects:
1. **Resolution & Aspect Ratio:** Rejects != `1080x1920` (SAR 1:1).
2. **A/V Sync & Duration Drift:** Rejects audio/video stream duration mismatch > `0.25s` or exceeding platform ceiling.
3. **Caption Integrity:** Verifies ASS/burned captions exist when speech transcript is non-empty and caption timestamps fall within Reel bounds.
4. **Black Frames:** Injecting a 1.0s black segment fails `blackdetect` QC.
5. **Frozen Frames:** Injecting a 2.5s static duplicate segment fails `freezedetect` QC (unless explicitly tagged as intentional `freeze_frame` graphic).
6. **Silence & Audio Clipping:** Injecting prolonged dead air or > 0 dBFS clipped sine wave fails `silencedetect` / `astats` QC.
7. **Transition Continuity:** Validates timeline segment continuity with zero negative durations or out-of-bounds source trims.
8. **Text Safe Areas:** Rejects overlays/captions whose bounding boxes intersect Instagram Reels / YouTube Shorts UI zones.
9. **Duplicate Footage Across Reels:** Rejects duplicate primary source spans across separate Reels in the same project unless user explicitly enabled reuse.
10. **Container & Decode Integrity:** Verifies `ffprobe` streams, non-zero frames, thumbnail readability, and zero residual `.tmp` files.

---

## 4. Phase Acceptance Gate Protocol

Before moving from Phase $N$ to Phase $N+1$:
1. Run `uv run ruff check .` (0 errors).
2. Run type checks (`uv run mypy app engine` or `pyright`).
3. Run unit tests + phase integration tests (`uv run pytest ...`).
4. For rendering/UI phases, inspect actual generated `.mp4` metadata via `ffprobe`, inspect generated thumbnail/overlay frames by eye, and verify the React build (`npm run build`, `npx vitest run`).
