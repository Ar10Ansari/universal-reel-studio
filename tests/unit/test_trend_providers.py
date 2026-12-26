"""Unit tests for Trend Intelligence V2 providers, classification, and offline truthfulness."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from engine.trends.library import TrendEntry, TrendLibrary
from engine.trends.providers import (
    LocalCatalogTrendProvider,
    TrendRefreshService,
    UserCustomTrendProvider,
    YouTubePublicFeedProvider,
)


def test_catalog_contains_v2_audio_and_format_metadata() -> None:
    lib = TrendLibrary.load_from_file(Path("config/trends/trends_catalog.json"))
    assert len(lib.entries) >= 12
    for entry in lib.entries:
        assert entry.source_url.startswith("https://")
        assert entry.popularity_evidence
        assert entry.licensing_notes
        assert entry.trend_classification in {
            "verified_trending",
            "emerging",
            "established",
            "declining",
            "unverified",
        }


def test_offline_youtube_provider_honestly_labels_unavailable() -> None:
    provider = YouTubePublicFeedProvider(enabled=False)
    res = provider.fetch_trends(genre="sports", platform="youtube_shorts")
    assert res.live_verified is False
    assert res.entries == []
    assert "unavailable" in res.notice.lower() or "disabled" in res.notice.lower()


def test_youtube_public_feed_provider_parses_permitted_atom_and_marks_verified() -> None:
    sample_atom = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:yt="http://www.youtube.com/xml/schemas/2015">
  <title>YouTube Official Creators</title>
  <entry>
    <id>yt:video:abc12345</id>
    <title>Fast 2-Second Match Cut Hook Tutorial #Shorts</title>
    <link rel="alternate" href="https://www.youtube.com/watch?v=abc12345"/>
    <author><name>YouTube Creators</name></author>
    <published>2026-12-10T10:00:00+00:00</published>
  </entry>
</feed>"""
    provider = YouTubePublicFeedProvider(
        enabled=True,
        feed_fetcher=lambda _url: sample_atom,
    )
    res = provider.fetch_trends(genre="mixed", platform="youtube_shorts")
    assert res.live_verified is True
    assert len(res.entries) == 1
    entry = res.entries[0]
    assert entry.artist_or_creator == "YouTube Creators"
    assert entry.trend_classification == "emerging"
    assert entry.is_recommendation_only is False
    assert "Official feed entry" in entry.popularity_evidence


def test_user_custom_trend_provider_and_refresh_service(tmp_path: Path) -> None:
    cat_copy = tmp_path / "trends_catalog.json"
    TrendLibrary.load_from_file(Path("config/trends/trends_catalog.json")).save_to_file(cat_copy)
    user_path = tmp_path / "user_trends.json"

    user_provider = UserCustomTrendProvider(user_path)
    # Refuse unsafe commercial embedding
    with pytest.raises(ValueError, match="unlicensed"):
        user_provider.add_entry(
            TrendEntry(
                trend_id="bad_comm",
                category="audio_trend",
                title="Hit Pop Song Rip",
                description="Commercial track without license",
                genres=["vlog"],
                platforms=["instagram_reels"],
                source_url="https://example.com/track",
                observed_at="2026-12-10",
                music_license_safe=False,
            )
        )

    user_provider.add_entry(
        TrendEntry(
            trend_id="usr_moto_audio",
            category="audio_trend",
            title="Canyon Exhaust + Synth Riser Pairing",
            artist_or_creator="Creator Note",
            description="Native IG creator audio blend preserving bike exhaust below 1kHz.",
            genres=["motovlogging"],
            platforms=["instagram_reels"],
            mood="aggressive",
            bpm=134,
            source_url="https://creators.instagram.com/audio",
            observed_at="2026-12-12",
            popularity_evidence="Observed on IG Reels audio inspiration page (10+ creator reels)",
            trend_classification="verified_trending",
            is_recommendation_only=False,
            licensing_notes="Pair using Instagram Reels native licensed audio picker.",
            music_license_safe=True,
        )
    )

    service = TrendRefreshService(
        catalog_path=cat_copy,
        providers=[
            LocalCatalogTrendProvider(cat_copy),
            YouTubePublicFeedProvider(enabled=False),
            user_provider,
        ],
    )
    summary = service.refresh(reference_date=date(2026, 12, 14))
    assert summary.total_entries >= 13
    assert summary.live_providers_verified == 0
    assert summary.user_entries_added >= 1

    # Query back from refreshed library including fresh recommendation-marked audio items
    reloaded = TrendLibrary.load_from_file(cat_copy)
    matches = reloaded.query(
        genre="motovlogging",
        platform="instagram_reels",
        reference_date=date(2026, 12, 14),
    )
    ids = {m.entry.trend_id for m in matches}
    assert "usr_moto_audio" in ids
    # Recommendation-only entries retain honest flag
    recs = [m for m in matches if m.entry.is_recommendation_only]
    assert all(r.entry.trend_classification != "verified_trending" for r in recs)
