"""Modular, evidence-verified trend intelligence providers for V2."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field

from engine.trends.library import TrendEntry, TrendLibrary

logger = logging.getLogger(__name__)

_DEFAULT_YT_CREATOR_FEED = "https://www.youtube.com/feeds/videos.xml?channel_id=UCkRfArvrzheW2E7b6SVT7vQ"


class TrendProviderResult(BaseModel):
    """Standardized provider output carrying explicit live verification status."""

    provider_name: str
    entries: list[TrendEntry] = Field(default_factory=list)
    live_verified: bool = False
    notice: str = ""


class TrendProvider(Protocol):
    """Protocol implemented by all trend data providers."""

    provider_name: str

    def fetch_trends(
        self,
        genre: str | None = None,
        platform: str | None = None,
    ) -> TrendProviderResult:
        """Return validated trend entries and honest verification status."""


class LocalCatalogTrendProvider:
    """Provides curated, source-referenced patterns stored in local JSON catalog."""

    provider_name = "local_catalog"

    def __init__(self, catalog_path: Path) -> None:
        self.catalog_path = catalog_path

    def fetch_trends(
        self,
        genre: str | None = None,
        platform: str | None = None,
    ) -> TrendProviderResult:
        lib = TrendLibrary.load_from_file(self.catalog_path)
        filtered = [
            e
            for e in lib.entries
            if (not genre or genre in e.genres or "mixed" in e.genres)
            and (not platform or platform in e.platforms)
        ]
        return TrendProviderResult(
            provider_name=self.provider_name,
            entries=filtered,
            live_verified=False,
            notice="Loaded local curated trend & recommendation catalog.",
        )


def _extract_tag(block: str, tag: str) -> str:
    match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", block, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return ""
    return re.sub(r"\s+", " ", match.group(1)).strip()


def _extract_link_href(block: str) -> str:
    match = re.search(
        r"""<link[^>]+href=["'](https?://[^"']+)["']""",
        block,
        flags=re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


class YouTubePublicFeedProvider:
    """Permitted public YouTube official creator Atom feed (disabled offline by default)."""

    provider_name = "youtube_public_feed"

    def __init__(
        self,
        feed_url: str = _DEFAULT_YT_CREATOR_FEED,
        enabled: bool = False,
        feed_fetcher: Callable[[str], str] | None = None,
        timeout_sec: float = 6.0,
    ) -> None:
        self.feed_url = feed_url
        self.enabled = enabled
        self.feed_fetcher = feed_fetcher
        self.timeout_sec = timeout_sec

    def _default_fetch(self, url: str) -> str:
        if not url.startswith("https://"):
            raise ValueError("Refusing non-HTTPS trend feed URL")
        req = Request(url, headers={"User-Agent": "UniversalAIReelStudio/2.0"})  # noqa: S310
        with urlopen(req, timeout=self.timeout_sec) as resp:  # noqa: S310
            raw_bytes: bytes = resp.read(256_000)
            return raw_bytes.decode("utf-8", errors="replace")

    def fetch_trends(
        self,
        genre: str | None = None,
        platform: str | None = None,
    ) -> TrendProviderResult:
        if not self.enabled:
            return TrendProviderResult(
                provider_name=self.provider_name,
                entries=[],
                live_verified=False,
                notice=(
                    "Live YouTube public feed disabled (offline mode); "
                    "using local recommendations."
                ),
            )
        if platform and platform != "youtube_shorts":
            return TrendProviderResult(
                provider_name=self.provider_name,
                entries=[],
                live_verified=False,
                notice=f"Skipped YouTube public feed for platform {platform}.",
            )

        fetcher = self.feed_fetcher or self._default_fetch
        try:
            xml_text = fetcher(self.feed_url)
        except (URLError, TimeoutError, ValueError, OSError) as exc:
            logger.warning("YouTube public trend feed unavailable: %s", exc)
            return TrendProviderResult(
                provider_name=self.provider_name,
                entries=[],
                live_verified=False,
                notice=(
                    f"Live YouTube feed unavailable ({exc}); "
                    "labeled local guidance as recommendation."
                ),
            )

        if "<!ENTITY" in xml_text.upper() or "<!DOCTYPE" in xml_text.upper():
            return TrendProviderResult(
                provider_name=self.provider_name,
                entries=[],
                live_verified=False,
                notice="Rejected unsafe XML feed containing DTD/ENTITY declaration.",
            )

        entries: list[TrendEntry] = []
        for match in re.finditer(r"<entry\b[^>]*>(.*?)</entry>", xml_text, flags=re.DOTALL):
            block = match.group(1)
            raw_title = _extract_tag(block, "title")
            link = _extract_link_href(block)
            author = _extract_tag(block, "name") or "YouTube Official Creators"
            published = _extract_tag(block, "published")[:10]
            if not raw_title or not link or not re.match(r"^\d{4}-\d{2}-\d{2}$", published):
                continue

            slug = hashlib.sha256(link.encode("utf-8")).hexdigest()[:10]
            target_genres = [genre] if genre else ["mixed"]
            entries.append(
                TrendEntry(
                    trend_id=f"yt_pub_{slug}",
                    category="genre_trend",
                    title=raw_title[:120],
                    artist_or_creator=author[:120],
                    description=(
                        f"Permitted public creator briefing from {author}: {raw_title[:240]}"
                    ),
                    genres=target_genres,
                    platforms=["youtube_shorts"],
                    source_url=link,
                    observed_at=published,
                    last_verified_at=date.today().isoformat(),
                    freshness_ttl_days=45,
                    popularity_evidence=f"Official feed entry published {published} at {link}",
                    trend_classification="emerging",
                    is_recommendation_only=False,
                    licensing_notes=(
                        "Editorial workflow guidance; use YouTube Shorts licensed audio library."
                    ),
                    verified=True,
                    music_license_safe=True,
                )
            )
            if len(entries) >= 8:
                break

        return TrendProviderResult(
            provider_name=self.provider_name,
            entries=entries,
            live_verified=bool(entries),
            notice=f"Fetched {len(entries)} public creator feed entries."
            if entries
            else "No matching public creator entries returned.",
        )


class UserCustomTrendProvider:
    """Stores creator-observed trends locally in JSON with validation."""

    provider_name = "user_custom"

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path

    def _load(self) -> list[TrendEntry]:
        if not self.store_path.exists():
            return []
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        return [TrendEntry.model_validate(item) for item in raw.get("entries", [])]

    def add_entry(self, entry: TrendEntry) -> TrendEntry:
        if not entry.music_license_safe:
            raise ValueError("Refusing trend entry containing unlicensed commercial music")
        entries = [e for e in self._load() if e.trend_id != entry.trend_id]
        entries.append(entry)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(
            json.dumps({"entries": [e.model_dump() for e in entries]}, indent=2),
            encoding="utf-8",
        )
        return entry

    def fetch_trends(
        self,
        genre: str | None = None,
        platform: str | None = None,
    ) -> TrendProviderResult:
        entries = [
            e
            for e in self._load()
            if (not genre or genre in e.genres or "mixed" in e.genres)
            and (not platform or platform in e.platforms)
        ]
        return TrendProviderResult(
            provider_name=self.provider_name,
            entries=entries,
            live_verified=False,
            notice=f"Loaded {len(entries)} creator-recorded trend entries.",
        )


class TrendRefreshSummary(BaseModel):
    """Summary returned after refreshing trends across configured providers."""

    refreshed_at: str
    total_entries: int
    live_providers_verified: int
    user_entries_added: int
    provider_notices: dict[str, str] = Field(default_factory=dict)


class TrendRefreshService:
    """Merges verified trend updates across modular providers into the catalog."""

    def __init__(
        self,
        catalog_path: Path,
        providers: list[TrendProvider],
    ) -> None:
        self.catalog_path = catalog_path
        self.providers = providers

    def refresh(
        self,
        genre: str | None = None,
        platform: str | None = None,
        reference_date: date | None = None,
    ) -> TrendRefreshSummary:
        ref_str = (reference_date or date.today()).isoformat()
        library = TrendLibrary.load_from_file(self.catalog_path)
        notices: dict[str, str] = {}
        live_count = 0
        user_count = 0

        for provider in self.providers:
            res = provider.fetch_trends(genre=genre, platform=platform)
            notices[provider.provider_name] = res.notice
            if res.live_verified:
                live_count += 1
            for entry in res.entries:
                if not entry.music_license_safe:
                    continue
                if provider.provider_name == "user_custom":
                    user_count += 1
                new_verified_at = (
                    ref_str if res.live_verified else entry.last_verified_at
                )
                updated = entry.model_copy(update={"last_verified_at": new_verified_at})
                library.add_or_update(updated)

        library.save_to_file(self.catalog_path)
        return TrendRefreshSummary(
            refreshed_at=ref_str,
            total_entries=len(library.entries),
            live_providers_verified=live_count,
            user_entries_added=user_count,
            provider_notices=notices,
        )
