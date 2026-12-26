"""Unit tests for Trend Intelligence catalog validation and freshness tracking."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from engine.trends.library import TrendEntry, TrendLibrary


def test_trend_entry_requires_evidence_source_and_date() -> None:
    with pytest.raises(ValidationError):
        TrendEntry(
            trend_id="bad_1",
            category="hook_format",
            title="Mystery Hook",
            description="No evidence provided",
            genres=["vlog"],
            platforms=["instagram_reels"],
            source_url="",
            observed_at="2026-11-01",
        )


def test_trend_library_loads_catalog_and_evaluates_freshness(tmp_path: Path) -> None:
    lib = TrendLibrary.load_from_file(Path("config/trends/trends_catalog.json"))
    assert len(lib.entries) >= 8

    # Query by genre and check freshness computed relative to reference date
    ref = date(2026, 12, 14)
    moto_trends = lib.query(genre="motovlogging", reference_date=ref)
    assert len(moto_trends) >= 1
    assert all(t.freshness_status in {"fresh", "aging", "stale"} for t in moto_trends)
    assert all(t.entry.source_url.startswith("https://") for t in moto_trends)

    # Add/refresh new verified trend cleanly onto temp catalog
    temp_cat = tmp_path / "catalog.json"
    lib.save_to_file(temp_cat)
    reloaded = TrendLibrary.load_from_file(temp_cat)
    added = reloaded.add_or_update(
        TrendEntry(
            trend_id="test_trend_fresh",
            category="caption_style",
            title="Two-Tone Keyword Highlight",
            description="Word-level accent highlight keeping safe bottom margin",
            genres=["educational", "podcast_interview"],
            platforms=["instagram_reels", "youtube_shorts"],
            source_url="https://creators.instagram.com/blog",
            observed_at="2026-12-01",
            freshness_ttl_days=90,
            music_license_safe=True,
        )
    )
    assert added.trend_id == "test_trend_fresh"
    fresh_hits = reloaded.query(genre="educational", reference_date=ref, include_stale=False)
    assert any(
        h.entry.trend_id == "test_trend_fresh" and h.freshness_status == "fresh"
        for h in fresh_hits
    )
