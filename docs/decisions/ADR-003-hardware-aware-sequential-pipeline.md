# ADR-003: Hardware-Aware Sequential Pipeline, CPU INT8 Whisper, and Probed NVENC

## Status
Accepted

## Date
2026-12-14

## Context
The target machine is modest:
- CPU: 4 cores / 8 threads
- RAM: 16 GB, much of it used by other desktop applications
- GPU: optional, 4 GB VRAM
- No CUDA Toolkit or cuDNN assumed

## Decision
1. Run heavy pipeline stages (proxy generation, OpenCV scene/visual pass, Faster-Whisper transcription, FFmpeg rendering) **sequentially** inside the orchestrator with explicit object cleanup and `gc.collect()` between stages.
2. Default `faster-whisper` (`ctranslate2`) to `device="cpu"`, `compute_type="int8"`, lightweight `base` (or `small`) model, avoiding multi-gigabyte PyTorch/CUDA toolkit wheel downloads and CUDA DLL crashes.
3. Probe `h264_nvenc` at runtime with a synthetic 0.5s encode; use NVENC when verified, and automatically fall back to `libx264` (`-preset medium` / `veryfast`) on any probe or encoder failure.
4. Generate 540p proxies (`processing/proxies/`) for fast visual/scene analysis while rendering final `1080x1920` exports directly from untouched source files.

## Consequences
- Predictable memory footprint (< 2.5 GB RSS) without OOM crashes on 16 GB RAM / 4 GB VRAM systems.
- Fast hardware-accelerated H.264 exports on supported NVIDIA GPUs with rock-solid CPU fallback.
