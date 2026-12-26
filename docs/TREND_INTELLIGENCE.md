# Trending Audio & Trend Intelligence V2 (`docs/TREND_INTELLIGENCE.md`)

**Module:** `engine/trends/`  
**Catalog:** `config/trends/trends_catalog.json`

---

## 1. Evidence & Truthfulness Principles

1. **Zero Fabricated Virality:** The engine never claims a song or format is "viral" or invents popularity metrics.
2. **Explicit Classification:** Every trend record carries a strict `TrendClassification`:
   - `verified_trending`: Observed in a permitted, verified source within the fresh window with explicit popularity evidence.
   - `emerging`: Newly observed pattern with early creator adoption evidence.
   - `established`: Proven recurring short-form convention (e.g., 3-second cold open, safe-zone captions).
   - `declining`: Past primary TTL window or showing waning freshness.
   - `unverified`: Local/user draft lacking live platform verification.
3. **Recommendation vs Live Verified Distinction:** When live platform APIs/feeds are unavailable offline, entries are explicitly flagged `is_recommendation_only=True` or classified honestly as `established` / `recommendation` rather than falsely claiming live trending status.

---

## 2. Metadata Schema (`TrendEntry`)

Each entry stores:
- `trend_id`, `trend_name` (`title`), `artist_or_creator`
- `category` (`audio_trend`, `hook_format`, `editing_pattern`, `transition`, `caption_style`, `music_reference`, `genre_trend`)
- `source_url`, `platforms` (`instagram_reels`, `youtube_shorts`)
- `genres`, `mood`, `bpm` (optional)
- `observed_at`, `last_verified_at`, `freshness_ttl_days`
- `popularity_evidence`, `trend_classification`, `is_recommendation_only`
- `licensing_notes`, `music_license_safe`

---

## 3. Modular Provider Architecture (`engine/trends/providers.py`)

`TrendProvider` protocol enables clean expansion without modifying consumers:
1. `LocalCatalogTrendProvider`: Loads curated verified patterns and audio-direction references from `config/trends/trends_catalog.json`.
2. `YouTubePublicFeedProvider`: Optional permitted public Atom/RSS or YouTube Data API v3 provider (never scrapes private pages; gracefully returns empty/offline notice when disabled or unreachable).
3. `UserCustomTrendProvider`: Stores creator-supplied permitted trend observations inside SQLite/JSON.
4. `TrendRefreshService`: Queries enabled providers, validates every entry via Pydantic (`music_license_safe` and `source_url` required), updates `last_verified_at` timestamps, and persists refreshed state cleanly.
