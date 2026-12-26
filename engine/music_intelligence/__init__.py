"""V2 AI Music Intelligence Engine: local DSP, footage mood profiling, and 7-factor matching."""

from engine.music_intelligence.analyzer import (
    analyze_music_file,
    classify_music_moods,
    detect_audio_segments,
)
from engine.music_intelligence.catalog import (
    build_user_track_candidate,
    get_default_music_directions,
    load_verified_project_music,
)
from engine.music_intelligence.footage_mood import analyze_footage_musical_profile
from engine.music_intelligence.matcher import (
    COMPATIBILITY_WEIGHTS,
    score_music_compatibility,
    select_best_music,
)
from engine.music_intelligence.models import (
    AudioSegmentInfo,
    AudioSegmentKind,
    EmotionalToneProfile,
    FootageMusicProfile,
    MusicCandidate,
    MusicCandidateSourceType,
    MusicCompatibilityBreakdown,
    MusicLicenseStatus,
    MusicMatchResult,
    MusicMood,
    MusicTrackAnalysis,
)

__all__ = [
    "COMPATIBILITY_WEIGHTS",
    "AudioSegmentInfo",
    "AudioSegmentKind",
    "EmotionalToneProfile",
    "FootageMusicProfile",
    "MusicCandidate",
    "MusicCandidateSourceType",
    "MusicCompatibilityBreakdown",
    "MusicLicenseStatus",
    "MusicMatchResult",
    "MusicMood",
    "MusicTrackAnalysis",
    "analyze_footage_musical_profile",
    "analyze_music_file",
    "build_user_track_candidate",
    "classify_music_moods",
    "detect_audio_segments",
    "get_default_music_directions",
    "load_verified_project_music",
    "score_music_compatibility",
    "select_best_music",
]
