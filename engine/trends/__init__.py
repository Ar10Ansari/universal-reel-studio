"""Trend intelligence package with evidence, freshness, and modular providers."""

from engine.trends.library import (
    TrendCategory,
    TrendClassification,
    TrendEntry,
    TrendLibrary,
    TrendMatch,
)
from engine.trends.providers import (
    LocalCatalogTrendProvider,
    TrendProvider,
    TrendProviderResult,
    TrendRefreshService,
    TrendRefreshSummary,
    UserCustomTrendProvider,
    YouTubePublicFeedProvider,
)

__all__ = [
    "LocalCatalogTrendProvider",
    "TrendCategory",
    "TrendClassification",
    "TrendEntry",
    "TrendLibrary",
    "TrendMatch",
    "TrendProvider",
    "TrendProviderResult",
    "TrendRefreshService",
    "TrendRefreshSummary",
    "UserCustomTrendProvider",
    "YouTubePublicFeedProvider",
]
