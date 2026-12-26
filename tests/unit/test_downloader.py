"""Unit tests for permitted yt-dlp ingestion, SSRF guards, and path safety."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.security.paths import PathSecurityError
from engine.ingestion.downloader import (
    DownloadRequest,
    download_permitted_media,
    validate_permitted_media_url,
)


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://example.com/video.mp4",
        "file:///C:/Windows/System32/drivers/etc/hosts",
        "https://localhost/clip.mp4",
        "https://127.0.0.1:8080/clip.mp4",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/internal.mp4",
        "https://192.168.1.25/lan.mp4",
        "https://[::1]/loopback.mp4",
        "https://myserver.local/stream.mp4",
    ],
)
def test_url_validator_blocks_ssrf_and_non_https(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_permitted_media_url(bad_url)


def test_downloader_refuses_unpermitted_or_traversal_requests(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="permitted=True"):
        download_permitted_media(
            DownloadRequest(
                url="https://example.org/demo.mp4",
                permitted=False,
                target_kind="raw_footage",
            ),
            dest_root=tmp_path / "raw footage",
            ffmpeg_path=None,
        )

    with pytest.raises(PathSecurityError):
        download_permitted_media(
            DownloadRequest(
                url="https://example.org/demo.mp4",
                permitted=True,
                target_kind="references",
                subfolder="../../outside",
            ),
            dest_root=tmp_path / "references",
            ffmpeg_path=None,
        )


def test_downloader_configures_ytdlp_safely_and_confirms_output(tmp_path: Path) -> None:
    captured_opts: dict[str, Any] = {}
    target_root = tmp_path / "references"

    class FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.update(opts)

        def __enter__(self) -> FakeYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            assert download is True
            out = Path(target_root) / "cinematic" / "sample_ref.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"FAKE_MP4_DATA")
            return {
                "id": "demo123",
                "title": "Sample Reference Clip",
                "duration": 18.5,
                "ext": "mp4",
                "requested_downloads": [{"filepath": str(out)}],
            }

    res = download_permitted_media(
        DownloadRequest(
            url="https://cdn.example.org/watch?v=demo123",
            permitted=True,
            target_kind="references",
            subfolder="cinematic",
            max_filesize_mb=100,
        ),
        dest_root=target_root,
        ydl_factory=FakeYDL,
    )

    assert captured_opts["noplaylist"] is True
    assert captured_opts["restrictfilenames"] is True
    assert captured_opts["max_filesize"] == 100 * 1024 * 1024
    assert res.saved_path.exists()
    assert res.saved_path.parent == (target_root / "cinematic").resolve()
    assert res.title == "Sample Reference Clip"
