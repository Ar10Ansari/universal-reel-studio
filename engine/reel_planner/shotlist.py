"""Beat-accurate shot lists: author a cut in beats and compile it to an EditDecisionPlan.

A shot's length is given in beats of the chosen music, and a source moment (for example the
bat-on-ball contact found by the impact detector) can be pinned to an exact beat inside the
shot.  Source in/out points and speed-ramp points are derived from that, so sync is by
construction rather than by nudging trims.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from app.models.common import PlatformTarget
from app.models.media import MediaAsset
from app.models.plan import (
    CaptionSpec,
    EditDecisionPlan,
    GraphicOverlaySpec,
    GraphicType,
    SoundDesignSpec,
    SpeedRampPoint,
    TimelineSegmentPlan,
    TransitionType,
)
from app.models.project import BrandConfig


class ShotSpec(BaseModel):
    """One shot, measured in beats."""

    clip: str = Field(..., description="File name, stem (CLIP_0101) or asset id")
    beats: float = Field(gt=0.0, le=64.0)
    start: float | None = Field(default=None, ge=0.0, description="Source in-point in seconds")
    anchor: float | None = Field(default=None, ge=0.0, description="Source moment to pin")
    anchor_beat: float = Field(default=0.0, ge=0.0, description="Beats into the shot")
    speed: float | list[tuple[float, float]] = Field(
        default=1.0, description="Constant speed, or [beats, speed] pieces in playback order"
    )
    freeze_beats: float = Field(default=0.0, ge=0.0, le=6.0)
    look: str | None = None
    zoom: tuple[float, float] | None = None
    crop: tuple[float, float] = (0.5, 0.5)
    exposure_ev: float = 0.0
    audio_db: float | None = Field(default=None, description="Camera audio gain; None mutes")
    sound_delay_ms: float = Field(
        default=0.0,
        ge=0.0,
        le=200.0,
        description=(
            "How late this clip's sound arrives after its picture (subject distance / 343 m/s). "
            "The sound is played that much earlier so a hit is heard on the frame it is seen."
        ),
    )
    transition: TransitionType = TransitionType.HARD_CUT
    transition_sec: float = 0.25
    motion_blur: bool = False
    note: str = "shot"

    @model_validator(mode="after")
    def _check(self) -> ShotSpec:
        if (self.start is None) == (self.anchor is None):
            raise ValueError(f"{self.clip}: give exactly one of start or anchor")
        if self.freeze_beats >= self.beats:
            raise ValueError(f"{self.clip}: freeze_beats must be shorter than beats")
        return self

    def pieces(self) -> list[tuple[float, float]]:
        """[beats, speed] pieces covering the moving part of the shot."""
        moving = self.beats - self.freeze_beats
        if not isinstance(self.speed, list):
            return [(moving, float(self.speed))]
        out: list[tuple[float, float]] = []
        left = moving
        for beats, speed in self.speed:
            if left <= 1e-9:
                break
            take = min(beats, left)
            out.append((take, speed))
            left -= take
        if left > 1e-9 and out:  # the last speed carries on to the end of the shot
            out[-1] = (out[-1][0] + left, out[-1][1])
        return out or [(moving, 1.0)]


class TitleSpec(BaseModel):
    """A title placed on the beat grid."""

    text: str
    sub: str = ""
    at_beat: float = Field(ge=0.0)
    beats: float = Field(gt=0.0)
    style: str = "impact"
    x: float = 0.5
    y: float = 0.30
    motion: str = "rise"
    fade_in: float = 0.22
    fade_out: float = 0.30


class SfxSpec(BaseModel):
    """A sound effect placed on the beat grid (offset_sec shifts it, e.g. to lead into a cut)."""

    cue: str
    at_beat: float = Field(ge=0.0)
    gain_db: float = -9.0
    offset_sec: float = 0.0


class MusicSpec(BaseModel):
    """Music bed and its beat grid.  ``start_beat`` is the track beat at timeline zero."""

    path: str
    bpm: float = Field(ge=40.0, le=220.0)
    first_beat_sec: float = Field(default=0.0, ge=0.0)
    start_beat: int = Field(default=0, ge=0)
    gain_db: float = -8.0
    fade_in_sec: float = 0.04
    fade_out_sec: float = 0.6
    license_terms: str = ""


class ShotList(BaseModel):
    """A whole cut expressed on the music's beat grid."""

    reel_id: str
    project_id: str = "manual"
    title: str
    genre: str = "sports"
    look: str = "clean"
    effects: list[str] = Field(default_factory=list)
    fps: int = 30
    music: MusicSpec
    shots: list[ShotSpec] = Field(min_length=1)
    titles: list[TitleSpec] = Field(default_factory=list)
    sfx: list[SfxSpec] = Field(default_factory=list)
    accent_color: str = "#FFC42E"
    loudness_lufs: float = -14.0


def resolve_clip(name: str, assets: list[MediaAsset]) -> MediaAsset:
    """Find an asset by id, file name or stem (``CLIP_0101`` matches ``CLIP_0101.MOV.mp4``)."""
    wanted = name.strip().lower()
    for asset in assets:
        stem = Path(asset.filename).name.lower()
        if wanted in {asset.asset_id.lower(), stem, stem.split(".")[0]}:
            return asset
    raise ValueError(f"Shot list references unknown clip: {name}")


def compile_shot(shot: ShotSpec, asset: MediaAsset, period: float) -> TimelineSegmentPlan:
    """Turn one beat-measured shot into exact source in/out points and speed-ramp points."""
    pieces = shot.pieces()
    if shot.anchor is not None:
        # Walk the speed pieces to find how much source time passes before the anchor's beat.
        beats_left = shot.anchor_beat
        lead_src = 0.0
        for beats, speed in pieces:
            take = min(beats, beats_left)
            lead_src += take * period * speed
            beats_left -= take
            if beats_left <= 1e-9:
                break
        if beats_left > 1e-9:
            raise ValueError(f"{shot.clip}: anchor_beat lies beyond the moving part of the shot")
        source_in = shot.anchor - lead_src
    else:
        source_in = float(shot.start or 0.0)
    ramp: list[SpeedRampPoint] = []
    cursor = source_in
    for i, (beats, speed) in enumerate(pieces):
        if i > 0:
            ramp.append(SpeedRampPoint(source_sec=round(cursor, 5), speed=speed))
        cursor += beats * period * speed
    source_out = cursor
    if source_in < -1e-6 or source_out > asset.duration_sec + 1e-3:
        raise ValueError(
            f"{shot.clip}: needs source {source_in:.2f}-{source_out:.2f}s but the clip runs "
            f"0-{asset.duration_sec:.2f}s; shorten the shot, move the anchor beat or change speed"
        )
    return TimelineSegmentPlan(
        asset_id=asset.asset_id,
        source_in=round(max(0.0, source_in), 5),
        source_out=round(min(source_out, asset.duration_sec), 5),
        speed=pieces[0][1],
        speed_ramp=ramp,
        exposure_ev=shot.exposure_ev,
        zoom_from=shot.zoom[0] if shot.zoom else None,
        zoom_to=shot.zoom[1] if shot.zoom else None,
        transition_duration_sec=shot.transition_sec,
        mute_audio=shot.audio_db is None,
        audio_gain_db=shot.audio_db if shot.audio_db is not None else 0.0,
        audio_advance_sec=shot.sound_delay_ms / 1000.0,
        crop_center_x=shot.crop[0],
        crop_center_y=shot.crop[1],
        color_grade_preset=shot.look,
        motion_blur=shot.motion_blur,
        freeze_at_end_sec=shot.freeze_beats * period,
        transition_in=shot.transition,
        rationale=shot.note if len(shot.note) >= 3 else "shot",
    )


def compile_shot_list(shot_list: ShotList, assets: list[MediaAsset]) -> EditDecisionPlan:
    """Compile a beat-measured shot list into a renderable EditDecisionPlan."""
    music = shot_list.music
    period = 60.0 / music.bpm
    segments = [
        compile_shot(shot, resolve_clip(shot.clip, assets), period) for shot in shot_list.shots
    ]
    total = sum(shot.beats for shot in shot_list.shots) * period
    graphics = [
        GraphicOverlaySpec(
            overlay_id=f"title_{n:02d}",
            graphic_type=GraphicType.KINETIC_TITLE,
            start_sec=t.at_beat * period,
            end_sec=min(total, (t.at_beat + t.beats) * period),
            title=t.text,
            subtitle=t.sub,
            anchor_x=t.x,
            anchor_y=t.y,
            style=t.style,
            motion=t.motion,
            fade_in_sec=t.fade_in,
            fade_out_sec=t.fade_out,
            rationale="authored title",
        )
        for n, t in enumerate(shot_list.titles)
    ]
    cues: list[dict[str, float | str]] = [
        {
            "cue": s.cue,
            "time_sec": max(0.0, s.at_beat * period + s.offset_sec),
            "gain_db": s.gain_db,
        }
        for s in shot_list.sfx
    ]
    sound = SoundDesignSpec(
        normalize_lufs=shot_list.loudness_lufs,
        duck_ambient_during_speech=False,
        sfx_cues=cues,
        music_output_mode="licensed_music_mix",
        music_track_path=music.path,
        music_start_sec=music.first_beat_sec + music.start_beat * period,
        music_gain_db=music.gain_db,
        music_fade_in_sec=music.fade_in_sec,
        music_fade_out_sec=music.fade_out_sec,
        music_bpm=music.bpm,
        music_first_beat_sec=music.first_beat_sec,
        music_license_verified=True,
        music_license_terms=music.license_terms,
    )
    return EditDecisionPlan(
        reel_id=shot_list.reel_id,
        project_id=shot_list.project_id,
        title=shot_list.title,
        platform_targets=[PlatformTarget.INSTAGRAM_REELS],
        target_duration_sec=min(180.0, max(1.0, total)),
        genre=shot_list.genre,
        style_preset="authored_shot_list",
        color_grade=shot_list.look,
        visual_effects=shot_list.effects,
        pacing_bpm_sync=True,
        hook_rationale="authored shot list",
        timeline_segments=segments,
        captions=CaptionSpec(enabled=False),
        graphics=graphics,
        sound_design=sound,
        brand=BrandConfig(accent_color=shot_list.accent_color),
        export_fps=shot_list.fps,
        ai_source="shot_list",
    )
