"""Media asset, scene detection, and audio intelligence models."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.models.common import CameraMotionType


class MediaType(StrEnum):
    """Supported asset media categories."""

    VIDEO = "video"
    AUDIO = "audio"


class MediaAsset(BaseModel):
    """Immutable source media file metadata and optional proxy path."""

    asset_id: str
    project_id: str
    source_path: str
    filename: str
    sha256_prefix: str
    file_size_bytes: int = Field(ge=0)
    media_type: MediaType
    duration_sec: float = Field(default=0.0, ge=0.0)
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    fps: float = Field(default=0.0, ge=0.0)
    codec_video: str | None = None
    codec_audio: str | None = None
    has_audio: bool = False
    rotation_deg: int = 0
    pix_fmt: str | None = None
    bit_depth: int = Field(default=8, ge=8, le=16)
    color_transfer: str | None = None
    color_primaries: str | None = None
    color_space: str | None = None
    is_variable_frame_rate: bool = False
    proxy_path: str | None = None
    metadata_tags: dict[str, str] = Field(default_factory=dict)

    @property
    def is_hdr(self) -> bool:
        """True for HLG (ARIB STD-B67) or PQ (SMPTE 2084) sources that need SDR tone mapping."""
        return (self.color_transfer or "").lower() in {"arib-std-b67", "smpte2084"}


class SceneSegment(BaseModel):
    """Detected visual shot or coherent sub-scene with quality and framing signals."""

    scene_id: str
    asset_id: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    sharpness_score: float = Field(default=0.5, ge=0.0, le=1.0)
    exposure_score: float = Field(default=0.5, ge=0.0, le=1.0)
    motion_score: float = Field(default=0.0, ge=0.0, le=1.0)
    camera_motion_type: CameraMotionType = Field(default=CameraMotionType.STATIC)
    subject_center_x: float = Field(default=0.5, ge=0.0, le=1.0)
    subject_center_y: float = Field(default=0.5, ge=0.0, le=1.0)
    has_face: bool = False
    visual_tags: list[str] = Field(default_factory=list)
    perceptual_hash: str = ""
    is_black_or_blank: bool = False
    is_frozen: bool = False
    shot_scale: Literal["wide", "medium", "close_up", "detail"] = "medium"
    is_obstructed: bool = False
    obstruction_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> SceneSegment:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be strictly greater than start_sec")
        return self

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


class AudioWord(BaseModel):
    """Word-level speech timestamp for animated caption synchronization."""

    word: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)


class TranscriptSegment(BaseModel):
    """Phrase-level speech transcript segment."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    text: str
    words: list[AudioWord] = Field(default_factory=list)


class AcousticEvent(BaseModel):
    """Detected non-speech or mixed acoustic cue."""

    event_type: str = Field(
        description="speech, music, silence, laughter, engine_sound, ambient, high_energy"
    )
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    energy_db: float = -60.0


class ImpactMoment(BaseModel):
    """Sharp transient (bat-on-ball, clap) timestamped from the camera audio."""

    time_sec: float = Field(ge=0.0)
    strength: float = Field(ge=0.0, le=1.0)
    peak_db: float = -60.0
    sharpness: float = Field(ge=0.0, le=1.0)


class AudioAnalysis(BaseModel):
    """Complete audio intelligence output for a single MediaAsset."""

    asset_id: str
    language: str | None = None
    transcript_segments: list[TranscriptSegment] = Field(default_factory=list)
    acoustic_events: list[AcousticEvent] = Field(default_factory=list)
    bpm_estimate: float | None = Field(default=None, ge=40.0, le=220.0)
    beat_timestamps: list[float] = Field(default_factory=list)
    rms_db: float = -60.0
    peak_db: float = -60.0
    clipping_events: int = Field(default=0, ge=0)
    snr_db: float = 0.0
    silence_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    audio_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    impact_events: list[ImpactMoment] = Field(default_factory=list)
