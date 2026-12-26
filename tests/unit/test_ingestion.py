"""Unit tests for non-destructive folder ingestion and fingerprinting."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from engine.ingestion.scanner import is_decodable_media, scan_footage_folder
from tests.fixtures.media_factory import create_test_audio, create_test_video


def test_scan_discovers_nested_media_without_modifying_files(tmp_path: Path) -> None:
    sub = tmp_path / "day1"
    sub.mkdir()
    vid = sub / "clip_a.mp4"
    aud = tmp_path / "voice.wav"
    ignored = tmp_path / "notes.txt"

    create_test_video(vid, duration_sec=1.0, width=320, height=180)
    create_test_audio(aud, duration_sec=1.0)
    empty_vid = sub / "empty_incomplete.MOV.mp4"
    empty_vid.write_bytes(b"")
    ignored.write_text("ignore me", encoding="utf-8")

    before_hash = hashlib.sha256(vid.read_bytes()).hexdigest()

    assets = scan_footage_folder("proj_1", tmp_path)
    assert len(assets) == 2
    assert empty_vid.exists() and empty_vid.stat().st_size == 0
    filenames = sorted(a.filename for a in assets)
    assert filenames == ["clip_a.mp4", "voice.wav"]

    after_hash = hashlib.sha256(vid.read_bytes()).hexdigest()
    assert before_hash == after_hash
    assert all(a.sha256_prefix for a in assets)

    # Distinct projects scanning the same folder get isolated asset IDs
    assets_proj2 = scan_footage_folder("proj_2", tmp_path)
    assert {a.asset_id for a in assets}.isdisjoint({a.asset_id for a in assets_proj2})


def test_scan_skips_undecodable_file_and_keeps_valid_clip(tmp_path: Path) -> None:
    fake = tmp_path / "not_really_video.mp4"
    fake.write_text("this is plain text, not an mp4 container\n" * 20, encoding="utf-8")
    good = create_test_video(tmp_path / "good.mp4", duration_sec=1.0, width=320, height=180)

    assert is_decodable_media(good) is True
    assert is_decodable_media(fake) is False

    assets = scan_footage_folder("proj_dec", tmp_path)
    assert [a.filename for a in assets] == ["good.mp4"]
    assert fake.exists()


def test_is_decodable_media_does_not_reject_without_ffprobe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "x.mp4"
    fake.write_bytes(b"junk")
    monkeypatch.setattr("engine.ingestion.scanner.shutil.which", lambda _name: None)
    assert is_decodable_media(fake) is True
