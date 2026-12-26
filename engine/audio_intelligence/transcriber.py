"""Faster-Whisper local transcription with lazy model load and explicit RAM cleanup."""

from __future__ import annotations

import gc
import wave
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.config.settings import AppSettings
from app.models.media import AudioWord, TranscriptSegment


def _load_wav_for_whisper(wav_path: Path) -> np.ndarray:
    """Load 16 kHz mono 16-bit PCM WAV directly as float32 numpy array (bypasses PyAV bug)."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        n_channels = wf.getnchannels()
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples


class TranscriberProtocol(Protocol):
    """Protocol implemented by local Faster-Whisper and test transcribers."""

    def transcribe(self, wav_path: Path) -> list[TranscriptSegment]:
        """Transcribe a 16 kHz mono WAV file into word-aligned segments."""
        ...

    def release(self) -> None:
        """Release model buffers from RAM."""
        ...


class NullTranscriber:
    """No-op transcriber used when audio has no speech or in fast offline tests."""

    def transcribe(self, wav_path: Path) -> list[TranscriptSegment]:
        _ = wav_path
        return []

    def release(self) -> None:
        return None


class FasterWhisperTranscriber:
    """Hardware-conscious Faster-Whisper INT8 wrapper scoped to workspace cache."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._model: Any = None
        self.last_detected_language: str | None = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self.settings.ensure_runtime_dirs()
            self._model = WhisperModel(
                self.settings.whisper_model,
                device=self.settings.whisper_device,
                compute_type=self.settings.whisper_compute_type,
                download_root=str(self.settings.hf_cache_dir),
            )
        return self._model

    def transcribe(self, wav_path: Path) -> list[TranscriptSegment]:
        """Run VAD-filtered transcription with word-level caption timestamps."""
        if not wav_path.exists():
            return []
        audio_np = _load_wav_for_whisper(wav_path)
        if audio_np.size == 0:
            return []

        model = self._ensure_loaded()
        segments_iter, info = model.transcribe(
            audio_np,
            vad_filter=True,
            word_timestamps=True,
            beam_size=2,
        )
        self.last_detected_language = getattr(info, "language", None)
        out: list[TranscriptSegment] = []
        for seg in segments_iter:
            text = str(seg.text or "").strip()
            if not text:
                continue
            words: list[AudioWord] = []
            for w in getattr(seg, "words", None) or []:
                w_txt = str(w.word or "").strip()
                if not w_txt:
                    continue
                words.append(
                    AudioWord(
                        word=w_txt,
                        start_sec=round(max(0.0, float(w.start)), 3),
                        end_sec=round(max(float(w.start) + 0.05, float(w.end)), 3),
                        probability=round(float(getattr(w, "probability", 1.0)), 3),
                    )
                )
            start_s = round(max(0.0, float(seg.start)), 3)
            end_s = round(max(start_s + 0.05, float(seg.end)), 3)
            out.append(TranscriptSegment(start_sec=start_s, end_sec=end_s, text=text, words=words))
        return out

    def release(self) -> None:
        """Explicitly unload Whisper weights before FFmpeg rendering."""
        if self._model is not None:
            self._model = None
            gc.collect()
