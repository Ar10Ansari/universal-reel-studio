"""Non-destructive media and permitted external URL ingestion package."""

from engine.ingestion.downloader import (
    DownloadRequest,
    DownloadResult,
    TargetMediaKind,
    download_permitted_media,
    validate_permitted_media_url,
)
from engine.ingestion.scanner import compute_fast_fingerprint, scan_footage_folder

__all__ = [
    "DownloadRequest",
    "DownloadResult",
    "TargetMediaKind",
    "compute_fast_fingerprint",
    "download_permitted_media",
    "scan_footage_folder",
    "validate_permitted_media_url",
]
