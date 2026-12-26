"""Tells speech that was really heard from words a transcriber invented out of noise."""

from __future__ import annotations

import re

from app.models.media import AudioWord, TranscriptSegment


def _script_family_count(text: str) -> int:
    families: set[str] = set()
    for ch in text:
        cp = ord(ch)
        if 0x0600 <= cp <= 0x06FF:
            families.add("arabic")
        elif 0x0900 <= cp <= 0x097F:
            families.add("devanagari")
        elif 0x0D00 <= cp <= 0x0D7F:
            families.add("malayalam")
        elif 0xAC00 <= cp <= 0xD7AF:
            families.add("hangul")
        elif 0x4E00 <= cp <= 0x9FFF:
            families.add("cjk")
    return len(families)


def is_reliable_speech(text: str, words: list[AudioWord] | None = None) -> bool:
    """Reject Whisper ambient noise hallucinations, stutters, and mixed-script garbage."""
    stripped = re.sub(r"[\W_]+", "", text)
    if len(stripped) < 2:
        return False
    tokens = [w.lower() for w in re.findall(r"[^\W_]+", text)]
    if not tokens:
        return False
    # Reject stutter loops like 'start, start, start, start'
    repeat_run = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            repeat_run += 1
            if repeat_run >= 3:
                return False
        else:
            repeat_run = 1
    mean_prob = (sum(w.probability for w in words) / float(len(words))) if words else 1.0
    if mean_prob < 0.72:
        return False
    # Reject single/tiny ambient noise fragments unless high confidence & multi-word
    if len(tokens) < 3 and mean_prob < 0.88:
        return False
    # Reject mixed non-Latin + Latin alphanumeric tokens from noisy ASR hallucinations
    has_ascii_alpha = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in text)
    families = _script_family_count(text)
    if families >= 1 and has_ascii_alpha and mean_prob < 0.90:
        return False
    if families >= 2 and mean_prob < 0.85:
        return False
    return not (families >= 1 and mean_prob < 0.78)


def segment_has_reliable_speech(tseg: TranscriptSegment) -> bool:
    return is_reliable_speech(tseg.text, tseg.words or None)
