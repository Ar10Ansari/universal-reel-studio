"""Unit tests for the analysis-proxy video filter chain."""

from __future__ import annotations

from app.models.media import MediaAsset, MediaType
from engine.media_intelligence.proxy import build_proxy_video_filter, proxy_filename


def _asset(color_transfer: str | None, width: int = 3840, height: int = 2160) -> MediaAsset:
    return MediaAsset(
        asset_id="asset_px",
        project_id="proj_px",
        source_path="clip.mov",
        filename="clip.mov",
        sha256_prefix="abc123",
        file_size_bytes=10,
        media_type=MediaType.VIDEO,
        width=width,
        height=height,
        color_transfer=color_transfer,
    )


def test_hlg_asset_gets_tonemapped_proxy_filter() -> None:
    vf = build_proxy_video_filter(_asset("arib-std-b67"), 540)
    assert vf.startswith("scale=-2:min(540")
    assert "tonemap=" in vf
    assert "zscale=" in vf
    assert vf.index("scale=") < vf.index("zscale=")


def test_sdr_asset_has_no_tonemapping() -> None:
    vf = build_proxy_video_filter(_asset("bt709"), 540)
    assert "fps=" not in vf
    assert "tonemap=" not in vf
    assert "zscale=" not in vf


def test_portrait_asset_caps_width() -> None:
    vf = build_proxy_video_filter(_asset(None, width=1080, height=1920), 540)
    assert "scale=min(540\\,iw):-2" in vf


def test_fps_filter_only_caps_high_frame_rates() -> None:
    for fps, capped in ((24.0, False), (25.0, False), (29.97, False), (30.0, False),
                        (50.0, True), (59.94, True)):
        asset = _asset("bt709").model_copy(update={"fps": fps})
        vf = build_proxy_video_filter(asset, 540)
        assert vf.startswith("fps=30,") is capped, fps


def test_proxy_filename_is_versioned() -> None:
    name = proxy_filename(_asset("bt709"))
    assert name.startswith("asset_px_abc123_v")
    assert name != "asset_px_abc123.mp4"
