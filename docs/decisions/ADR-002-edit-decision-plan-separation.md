# ADR-002: Strict JSON `EditDecisionPlan` Separation Between AI and FFmpeg Execution

## Status
Accepted

## Date
2026-12-14

## Context
Allowing an AI model or dynamic script generator to synthesize raw FFmpeg command strings or shell commands creates severe security risks (command injection via crafted filenames/metadata, prompt injection from transcripts) and fragility (syntax errors, unvalidated timestamps, safe-zone collisions).

## Decision
Enforce a strict architectural boundary:
1. Intelligence modules and the Creative Director (local deterministic engine + optional user-consented `google-genai` adapter) produce **only** a structured Pydantic V2 `EditDecisionPlan` JSON document.
2. Python deterministically validates asset IDs, trim bounds `[0, duration]`, safe-zone geometry, and graphic data provenance.
3. The Rendering Engine compiles validated plans into parameterized `subprocess.run(..., shell=False)` FFmpeg argument lists and controlled filtergraph script files.

## Alternatives Considered
- **LLM-generated FFmpeg CLI commands:** Rejected for command injection risk, non-determinism, and inability to run pre-render safe-zone/continuity validation.
- **MoviePy-only timeline execution:** Rejected as primary renderer due to memory overhead on 1080×1920 compositing and lack of native `h264_nvenc` / `libass` filtergraph speed.

## Consequences
- Safe against command/prompt injection.
- Plans are inspectable, diffable, testable without rendering, and support targeted revisions before re-rendering.
