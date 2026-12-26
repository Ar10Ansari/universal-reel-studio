"""Multi-label genre classifier combining transcript, filename, visual, and acoustic cues."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.models.analysis import GenrePrediction
from app.models.media import AudioAnalysis, MediaAsset, SceneSegment
from app.security.paths import SUPPORTED_AUDIO_EXTENSIONS
from engine.audio_intelligence.speech_reliability import segment_has_reliable_speech
from engine.genre_detection.registry import GenreProfile, GenreRegistry
from engine.genre_detection.strikes import strike_cue

# Cues nearly any clip carries.  They add to a genre's score but never choose the genre:
# floodlit cricket nets came out as "travel" on brightness, motion and background noise.
GENERIC_CUES = frozenset(
    {"high_motion", "bright_outdoor", "high_sharpness", "low_light",
     "ambient", "music", "silence", "speech", "high_energy"}  # high_energy only means loud
)  # fmt: skip
DEFINING_WEIGHT = 0.5  # a genre names its own signal by giving it at least this weight
MIN_AUDIO_SHARE = 0.15
MIN_VISUAL_SHARE = 0.20
MIN_SPOKEN_HITS = 2  # one keyword in a conversation is chance, two are a topic
# ... and so is a single one that keeps coming back.  The keyword lists hold everyday words
# ("wait", "day"), so in a long talk a fixed number of mentions is not enough.
MIN_TOPIC_SEGMENTS = 3
MIN_TOPIC_SHARE = 0.10
TYPED_WEIGHT = 2  # a word the user wrote counts as much as two that were transcribed
MIXED_SCORE = 0.25
MIN_PRIMARY_SCORE = 0.26


def _tokenize_text(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass(frozen=True)
class _Evidence:
    """What the footage and its owner say, before any genre is considered."""

    typed: set[str]  # words of the project name and the clips' file names
    spoken: set[str]  # words really heard
    topics: set[str]  # spoken words that keep coming back
    acoustic: dict[str, float]  # share of the sound per label, plus strike_hits
    visual: dict[str, float]  # share of the scenes per tag


def _has_own_signal(profile: GenreProfile, found: _Evidence) -> bool:
    """True when a cue that defines this genre, not one every clip carries, is present."""
    acoustic, visual = found.acoustic, found.visual
    for cue, weight in profile.acoustic_cues.items():
        if cue in GENERIC_CUES or weight < DEFINING_WEIGHT:
            continue
        if acoustic.get(cue, 0.0) >= MIN_AUDIO_SHARE:
            return True
    for cue, weight in profile.visual_cues.items():
        if cue in GENERIC_CUES or weight < DEFINING_WEIGHT:
            continue
        # A face says "vlog" or "interview" only when somebody is also talking.
        silent_face = cue == "face_present" and acoustic.get("speech", 0.0) < MIN_AUDIO_SHARE
        if visual.get(cue, 0.0) >= MIN_VISUAL_SHARE and not silent_face:
            return True
    return False


def _cue_score(
    cues: dict[str, float], shares: dict[str, float], notable: float
) -> tuple[float, list[str]]:
    score = sum(shares.get(cue, 0.0) * float(weight) for cue, weight in cues.items())
    shown = [f"{cue}({shares[cue]:.2f})" for cue in cues if shares.get(cue, 0.0) >= notable]
    return score, shown


def _score_profile(profile: GenreProfile, found: _Evidence) -> tuple[float, list[str]]:
    if profile.genre_id == "mixed":
        return MIXED_SCORE, []
    name = profile.genre_id
    keywords = list(dict.fromkeys(kw.lower() for kw in profile.keywords))
    typed_hits = [kw for kw in keywords if kw in found.typed]
    spoken_hits = [kw for kw in keywords if kw in found.spoken and kw not in found.typed]
    if len(spoken_hits) < MIN_SPOKEN_HITS and not found.topics.intersection(spoken_hits):
        spoken_hits = []
    kw_score = min(1.0, (TYPED_WEIGHT * len(typed_hits) + len(spoken_hits)) / 3.0)
    ac_raw, ac_shown = _cue_score(profile.acoustic_cues, found.acoustic, MIN_AUDIO_SHARE)
    vis_raw, vis_shown = _cue_score(profile.visual_cues, found.visual, MIN_VISUAL_SHARE)
    combined = min(
        1.0, 0.45 * kw_score + 0.30 * min(1.0, ac_raw * 1.4) + 0.25 * min(1.0, vis_raw * 1.3)
    )
    if not (typed_hits or spoken_hits or _has_own_signal(profile, found)):
        combined = min(combined, MIXED_SCORE)

    reasons: list[str] = []
    if typed_hits:
        reasons.append(f"{name} keywords in the project or file names: {', '.join(typed_hits[:4])}")
    if spoken_hits:
        reasons.append(f"{name} keywords spoken: {', '.join(spoken_hits[:4])}")
    if ac_shown:
        reasons.append(f"{name} audio: {', '.join(ac_shown)}")
    if vis_shown:
        reasons.append(f"{name} visual: {', '.join(vis_shown)}")
    return round(combined, 3), reasons


def classify_project_genres(
    registry: GenreRegistry,
    assets: list[MediaAsset],
    scenes: list[SceneSegment],
    audio_analyses: list[AudioAnalysis],
    manual_override: str | None = None,
    project_name: str = "",
) -> GenrePrediction:
    """Compute multi-label genre confidence scores with transparent evidence."""
    # Names of songs are left out: "Track 1.mp3" says nothing about the footage.
    clips = [
        a.filename
        for a in assets
        if Path(a.filename).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS
    ]
    typed = _tokenize_text(" ".join([project_name, *clips]))
    # Whisper writes words over background noise.  Only speech that was really heard counts.
    segments = [seg for aud in audio_analyses for seg in aud.transcript_segments]
    heard = [seg for seg in segments if segment_has_reliable_speech(seg)]
    mentions = Counter(word for seg in heard for word in _tokenize_text(seg.text))
    often = max(MIN_TOPIC_SEGMENTS, MIN_TOPIC_SHARE * len(heard))

    # Acoustic event distribution weighted by event duration
    ac_totals: dict[str, float] = {}
    ac_total_dur = 0.0
    for aud in audio_analyses:
        for evt in aud.acoustic_events:
            dur = max(0.0, evt.end_sec - evt.start_sec)
            ac_totals[evt.event_type] = ac_totals.get(evt.event_type, 0.0) + dur
            ac_total_dur += dur
    ac_fracs = (
        {k: v / ac_total_dur for k, v in ac_totals.items()} if ac_total_dur > 0 else {}
    )
    transcribed = any(aud.transcript_segments or aud.language for aud in audio_analyses)
    if transcribed and ac_total_dur > 0:
        # The "speech" label is only a frequency-band test; the transcriber's voice detector
        # knows better.  All its segments count here, also those whose words are too unsure
        # to be keywords: clear Hindi gets low word probabilities and is still talk.
        # Without any transcription the label is all there is.
        talk = sum(max(0.0, seg.end_sec - seg.start_sec) for seg in segments) / ac_total_dur
        ac_fracs["speech"] = min(ac_fracs.get("speech", 0.0), talk)
    ac_fracs["strike_hits"] = strike_cue(audio_analyses, scenes)

    # Visual tag distribution across scenes
    vis_counts: dict[str, int] = {}
    n_scenes = max(1, len(scenes))
    for sc in scenes:
        for tag in set(sc.visual_tags):
            vis_counts[tag] = vis_counts.get(tag, 0) + 1
    vis_fracs = {k: v / float(n_scenes) for k, v in vis_counts.items()}

    found = _Evidence(
        typed=typed,
        spoken=set(mentions),
        topics={word for word, n in mentions.items() if n >= often},
        acoustic=ac_fracs,
        visual=vis_fracs,
    )
    scores: dict[str, float] = {}
    evidence: list[str] = []
    for genre_id, profile in registry.profiles.items():
        score, reasons = _score_profile(profile, found)
        scores[genre_id] = score
        if score >= 0.30:
            evidence.extend(reasons)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    non_mixed = [(g, s) for g, s in ranked if g != "mixed" and s >= MIN_PRIMARY_SCORE]
    if non_mixed:
        primary = non_mixed[0][0]
        secondary = [g for g, _score in non_mixed[1:3]]
    else:
        primary = "mixed"
        secondary = []
        evidence.append("No strong specialized signal; defaulting to universal mixed style")

    if manual_override and manual_override not in registry.profiles:
        evidence.append(f"Manual genre '{manual_override}' requested outside default registry")

    return GenrePrediction(
        scores=scores,
        primary_genre=primary,
        secondary_genres=secondary,
        manual_override=manual_override,
        evidence=evidence[:12],
    )
