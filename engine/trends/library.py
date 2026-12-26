"""Curated Trend Intelligence catalog with freshness and license compliance."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

TrendCategory = Literal[
    "audio_trend",
    "hook_format",
    "editing_pattern",
    "transition",
    "caption_style",
    "music_reference",
    "genre_trend",
]

TrendClassification = Literal[
    "verified_trending",
    "emerging",
    "established",
    "declining",
    "unverified",
]


class TrendEntry(BaseModel):
    """Evidence-backed trend pattern or creator audio reference with licensing notes."""

    trend_id: str = Field(..., min_length=2, max_length=80)
    category: TrendCategory
    title: str = Field(..., min_length=3, max_length=120)
    artist_or_creator: str | None = Field(default=None, max_length=120)
    description: str = Field(..., min_length=5, max_length=400)
    genres: list[str] = Field(min_length=1)
    platforms: list[str] = Field(min_length=1)
    mood: str | None = Field(default=None, max_length=40)
    bpm: int | None = Field(default=None, ge=40, le=220)
    source_url: str = Field(..., min_length=8)
    observed_at: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    last_verified_at: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    freshness_ttl_days: int = Field(default=90, ge=7, le=365)
    popularity_evidence: str = Field(
        default="Documented creator best-practice reference",
        min_length=5,
        max_length=300,
    )
    trend_classification: TrendClassification = "established"
    is_recommendation_only: bool = False
    licensing_notes: str = Field(
        default="Safe editorial pattern or platform-native audio recommendation only.",
        min_length=5,
        max_length=300,
    )
    verified: bool = True
    music_license_safe: bool = True

    @field_validator("source_url")
    @classmethod
    def _validate_source_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
            raise ValueError("Trend source_url must be a valid http(s) evidence reference")
        return cleaned

    @field_validator("observed_at", "last_verified_at")
    @classmethod
    def _validate_observed_date(cls, value: str | None) -> str | None:
        if value is not None:
            date.fromisoformat(value)
        return value


class TrendMatch(BaseModel):
    """Trend query result enriched with computed freshness and effective status."""

    entry: TrendEntry
    age_days: int
    freshness_status: Literal["fresh", "aging", "stale"]
    effective_classification: TrendClassification = "established"


class TrendLibrary:
    """Manages local evidence-tracked trend entries without scraping private APIs."""

    def __init__(self, entries: list[TrendEntry]) -> None:
        self.entries = entries

    @classmethod
    def load_from_file(cls, catalog_path: Path) -> TrendLibrary:
        if not catalog_path.exists():
            return cls([])
        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
        entries = [TrendEntry.model_validate(item) for item in raw.get("entries", [])]
        return cls(entries)

    def save_to_file(self, catalog_path: Path) -> None:
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "catalog_version": "2.0.0",
            "policy": {
                "no_private_scraping": True,
                "no_unlicensed_music_embedding": True,
                "requires_source_and_observation_date": True,
                "honest_recommendation_labeling": True,
            },
            "entries": [e.model_dump() for e in self.entries],
        }
        catalog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_or_update(self, entry: TrendEntry) -> TrendEntry:
        if not entry.music_license_safe:
            raise ValueError("Refusing trend entry that embeds unlicensed commercial music")
        self.entries = [e for e in self.entries if e.trend_id != entry.trend_id]
        self.entries.append(entry)
        return entry

    def query(
        self,
        genre: str | None = None,
        platform: str | None = None,
        category: TrendCategory | None = None,
        mood: str | None = None,
        reference_date: date | None = None,
        include_stale: bool = True,
        include_unverified: bool = False,
    ) -> list[TrendMatch]:
        ref = reference_date or date.today()
        matches: list[TrendMatch] = []
        for entry in self.entries:
            if not entry.verified and not include_unverified:
                continue
            if genre and genre not in entry.genres and "mixed" not in entry.genres:
                continue
            if platform and platform not in entry.platforms:
                continue
            if category and entry.category != category:
                continue
            if mood and entry.mood and entry.mood != mood:
                continue

            anchor_date = entry.last_verified_at or entry.observed_at
            obs = date.fromisoformat(anchor_date)
            age_days = max(0, (ref - obs).days)
            status: Literal["fresh", "aging", "stale"]
            if age_days <= int(entry.freshness_ttl_days * 0.6):
                status = "fresh"
            elif age_days <= entry.freshness_ttl_days:
                status = "aging"
            else:
                status = "stale"

            if not include_stale and status == "stale":
                continue

            eff_cls: TrendClassification = entry.trend_classification
            if status == "stale" and eff_cls in {"verified_trending", "emerging"}:
                eff_cls = "declining"
            elif entry.is_recommendation_only and eff_cls == "verified_trending":
                eff_cls = "unverified"

            matches.append(
                TrendMatch(
                    entry=entry,
                    age_days=age_days,
                    freshness_status=status,
                    effective_classification=eff_cls,
                )
            )
        return matches
