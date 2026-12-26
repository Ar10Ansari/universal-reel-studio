# ADR-001: Local-First SQLite WAL and D-Drive Storage Isolation

## Status
Accepted

## Date
2026-12-14

## Context
Universal AI Reel Studio runs locally on Windows 11 with 16 GB RAM. The system drive may have little free space, while model downloads, proxies and renders are large.

The system requires reliable persistence for projects, media fingerprints, analysis caches, edit plans, QC reports, approval decisions, and creator preference calibration, as well as resumable crash recovery.

## Decision
1. Use embedded **SQLite 3 in WAL mode** stored at `data/reel_studio.db` inside the workspace, rather than an external database server (PostgreSQL/Docker).
2. Keep `HF_HOME`, `TORCH_HOME`, `TMP`/`TEMP`, proxy media and outputs inside the repository folder via `AppSettings`.

## Alternatives Considered
- **PostgreSQL + Celery/Redis:** Unnecessary operational overhead for a single-user local desktop/workstation video tool; consumes extra RAM.
- **Default system-drive user caches (`%LOCALAPPDATA%`, `~/.cache`):** Could exhaust a small system drive when installing Python ML/CV dependencies or downloading Whisper models.

## Consequences
- Zero external DB setup; atomic transactions and WAL support concurrent FastAPI reads during background job writes.
- All project artifacts stay portable and safe from system-drive disk exhaustion.
