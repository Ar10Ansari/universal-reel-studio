"""Local music direction catalog and verified user/royalty-free track builder."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from engine.music_intelligence.models import (
    MusicCandidate,
    MusicMood,
    MusicTrackAnalysis,
)

logger = logging.getLogger(__name__)


def get_default_music_directions() -> list[MusicCandidate]:
    """Return 12 non-embedding music direction archetypes covering every mood and genre."""
    specs: list[
        tuple[str, str, list[str], MusicMood, MusicMood, float, tuple[int, int], float, float, str]
    ] = [
        (
            "dir_cinematic_swell",
            "Anamorphic Strings & Sub Swell",
            ["cinematic", "travel", "mixed"],
            MusicMood.CINEMATIC,
            MusicMood.EMOTIONAL,
            88.0,
            (72, 104),
            0.62,
            0.82,
            "Wide orchestral/synth swell for visual reveals; add licensed cinematic score "
            "directly on platform.",
        ),
        (
            "dir_emotional_piano",
            "Delicate Felt Piano & Warm Pad",
            ["cinematic", "vlog", "podcast_interview"],
            MusicMood.EMOTIONAL,
            MusicMood.ROMANTIC,
            82.0,
            (68, 98),
            0.40,
            0.92,
            "Restrained harmonic piano leaving clean midrange space for heartfelt storytelling.",
        ),
        (
            "dir_dark_tension",
            "Low-End Midnight Synth & Bass Pulse",
            ["motovlogging", "sports", "cinematic"],
            MusicMood.DARK,
            MusicMood.SUSPENSEFUL,
            124.0,
            (110, 136),
            0.76,
            0.60,
            "Moody low-frequency drive for night rides, low-light shots, and intense build-ups.",
        ),
        (
            "dir_energetic_drive",
            "Kinetic Action Percussion & Bass",
            ["sports", "motovlogging", "travel", "mixed"],
            MusicMood.ENERGETIC,
            MusicMood.MOTIVATIONAL,
            132.0,
            (122, 148),
            0.88,
            0.45,
            "Fast percussive pulse suited to whip transitions, speed ramps, and action montages.",
        ),
        (
            "dir_motivational_climb",
            "Driving Pop-Rock Stomp & Riser",
            ["sports", "educational", "vlog"],
            MusicMood.MOTIVATIONAL,
            MusicMood.INSPIRATIONAL,
            118.0,
            (108, 134),
            0.72,
            0.68,
            "Forward momentum groove for progress arcs, training, and creator breakdowns.",
        ),
        (
            "dir_relaxed_lofi",
            "Warm Rhodes & Soft Vinyl Groove",
            ["vlog", "educational", "podcast_interview", "mixed"],
            MusicMood.RELAXED,
            MusicMood.ATMOSPHERIC,
            92.0,
            (80, 108),
            0.34,
            0.94,
            "Unobtrusive lo-fi bed preserving spoken clarity and conversational cadence.",
        ),
        (
            "dir_suspense_riser",
            "Pulsing Clockwork & Tension Hit",
            ["cinematic", "educational", "comedy", "motovlogging"],
            MusicMood.SUSPENSEFUL,
            MusicMood.DARK,
            110.0,
            (95, 126),
            0.66,
            0.72,
            "Curiosity-gap underscore building into a reveal or unexpected twist.",
        ),
        (
            "dir_romantic_velvet",
            "Sunlit Acoustic Guitar & Velvet Chords",
            ["product_beauty", "travel", "vlog"],
            MusicMood.ROMANTIC,
            MusicMood.RELAXED,
            96.0,
            (84, 110),
            0.46,
            0.86,
            "Warm silky texture for lifestyle, fashion lookbooks, and golden-hour aesthetics.",
        ),
        (
            "dir_playful_bounce",
            "Crisp Plucked Synth & Snappy Clap",
            ["comedy", "product_beauty", "vlog"],
            MusicMood.PLAYFUL,
            MusicMood.ENERGETIC,
            118.0,
            (106, 130),
            0.70,
            0.76,
            "Upbeat bouncy groove built for quick comedic timing and punchline cuts.",
        ),
        (
            "dir_aggressive_rev",
            "Industrial Sub Hit & Distortion Drive",
            ["motovlogging", "sports"],
            MusicMood.AGGRESSIVE,
            MusicMood.ENERGETIC,
            140.0,
            (126, 160),
            0.94,
            0.32,
            "High-impact beat-drop canvas paired with throttle peaks and sports highlights.",
        ),
        (
            "dir_inspirational_horizon",
            "Uplifting Indie Synth & Acoustic Build",
            ["travel", "educational", "cinematic", "mixed"],
            MusicMood.INSPIRATIONAL,
            MusicMood.ATMOSPHERIC,
            114.0,
            (102, 128),
            0.68,
            0.78,
            "Expansive horizon build leading to scenic reveals or educational takeaways.",
        ),
        (
            "dir_atmospheric_space",
            "Minimal Glass Texture & Deep Reverb",
            ["product_beauty", "cinematic", "podcast_interview", "travel"],
            MusicMood.ATMOSPHERIC,
            MusicMood.CINEMATIC,
            98.0,
            (78, 115),
            0.42,
            0.90,
            "Clean spatial ambience with low midrange density for sleek product framing "
            "and voice.",
        ),
    ]
    return [
        MusicCandidate(
            candidate_id=cid,
            title=title,
            artist="AI Music Direction Catalog",
            source_type="catalog_direction",
            genre_tags=genres,
            target_mood=m1,
            secondary_mood=m2,
            bpm=bpm,
            bpm_range=bpm_range,
            energy_level=energy,
            speech_friendliness=sf,
            track_path=None,
            platform_reference="Instagram Reels / YouTube Shorts platform audio picker",
            license_status="clean_recommendation",
            license_verified=False,
            licensing_notes=notes,
            embed_allowed=False,
        )
        for cid, title, genres, m1, m2, bpm, bpm_range, energy, sf, notes in specs
    ]


def build_user_track_candidate(
    track_path: Path,
    analysis: MusicTrackAnalysis,
    license_verified: bool,
    license_terms: str = "User-confirmed music usage rights",
    genre_tags: list[str] | None = None,
    candidate_id: str | None = None,
) -> MusicCandidate:
    """Create an embeddable user music candidate ONLY when usage rights are explicitly verified."""
    if not license_verified:
        raise ValueError(
            "Cannot embed user music without license_verified=True; use clean_export mode instead."
        )
    resolved = track_path.resolve()
    cid = candidate_id or f"usr_{hashlib.sha256(str(resolved).encode('utf-8')).hexdigest()[:10]}"
    bpm = analysis.bpm_estimate or 112.0
    bpm_lo = max(55, round(bpm - 14))
    bpm_hi = min(195, round(bpm + 14))

    return MusicCandidate(
        candidate_id=cid,
        title=analysis.title or resolved.stem,
        artist=analysis.artist or "User Supplied",
        source_type="user_uploaded",
        genre_tags=genre_tags or ["mixed"],
        target_mood=analysis.primary_mood,
        secondary_mood=analysis.secondary_mood,
        bpm=analysis.bpm_estimate,
        bpm_range=(bpm_lo, bpm_hi),
        energy_level=analysis.avg_energy,
        speech_friendliness=analysis.speech_friendliness,
        analysis=analysis,
        track_path=str(resolved),
        license_status="user_verified",
        license_verified=True,
        licensing_notes=license_terms,
        embed_allowed=True,
    )


def load_verified_project_music(user_music_dir: Path) -> list[MusicCandidate]:
    """Load any analyzed + license-verified user music metadata cached on disk."""
    if not user_music_dir.exists() or not user_music_dir.is_dir():
        return []
    candidates: list[MusicCandidate] = []
    for meta_file in sorted(user_music_dir.glob("*.music.json")):
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
            cand = MusicCandidate.model_validate(raw)
            if (
                cand.license_verified
                and cand.embed_allowed
                and cand.track_path
                and Path(cand.track_path).exists()
            ):
                candidates.append(cand)
        except Exception as exc:
            logger.warning("Skipping invalid user music metadata %s: %s", meta_file.name, exc)
    return candidates
