"""Tests for the synthesised sound pack: place of the event, level, bass, movement, files."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from engine.audio_intelligence import sfx_synth
from engine.audio_intelligence.sfx_synth import (
    CATALOGUE,
    FILE_PEAK_DB,
    RISER_STOP_SEC,
    SR,
    SoundSpec,
    ensure_designed_sfx,
    event_time,
    synthesise,
    true_peak_db,
)

SAMPLE = [
    "whoosh_short_lr_a", "whoosh_long_b", "whoosh_push_a", "whoosh_pull_b", "whoosh_spin_cw_a",
    "flash_a", "shake_a", "impact_a", "hit_a", "sub_drop_a", "reverse_swell_short_a", "tick_a",
    "text_hit_a", "camera_shutter_a", "riser_1000_a",
]  # fmt: skip


@pytest.fixture(scope="module")
def sounds() -> dict[str, np.ndarray]:
    return {name: synthesise(CATALOGUE[name]) for name in SAMPLE}


def _level(x: np.ndarray) -> float:
    return 10.0 * float(np.log10(np.mean(x**2) + 1e-12))


def _band(x: np.ndarray, kind: str, hz: float) -> np.ndarray:
    return np.asarray(sosfiltfilt(butter(6, hz, btype=kind, fs=SR, output="sos"), x, axis=0))


@pytest.mark.parametrize("name", SAMPLE)
def test_every_sound_is_clean_and_placed(sounds: dict[str, np.ndarray], name: str) -> None:
    spec, x = CATALOGUE[name], sounds[name]
    assert x.shape == (round(spec.length_sec * SR), 2)
    assert true_peak_db(x) == pytest.approx(FILE_PEAK_DB, abs=0.05)
    assert np.max(np.abs(x.mean(axis=0))) < 1e-3  # no DC
    assert np.max(np.abs(x[:4])) < 1e-3 and np.max(np.abs(x[-48:])) < 1e-3  # no clicks at the ends
    if spec.kind != "riser":
        assert event_time(x, spec.percussive) == pytest.approx(spec.peak_sec, abs=0.002)


@pytest.mark.parametrize("name", SAMPLE)
def test_only_marked_sounds_hold_bass(sounds: dict[str, np.ndarray], name: str) -> None:
    share = _level(_band(sounds[name], "low", 200.0)) - _level(sounds[name])
    assert (share > -6.0) if CATALOGUE[name].low_end else (share < -20.0)


def test_bass_sounds_survive_a_phone_speaker(sounds: dict[str, np.ndarray]) -> None:
    for name in ("impact_a", "sub_drop_a"):
        head = sounds[name][: SR // 5]
        assert _level(_band(head, "high", 300.0)) - _level(head) > -13.0


def test_whoosh_crosses_the_picture_the_right_way(sounds: dict[str, np.ndarray]) -> None:
    def right_minus_left(x: np.ndarray) -> float:
        return _level(x[:, 1]) - _level(x[:, 0])

    for name, sign in (("whoosh_short_lr_a", 1.0), ("whoosh_short_rl_a", -1.0)):
        spec = CATALOGUE[name]
        x, cut = synthesise(spec), round(spec.peak_sec * SR)
        assert right_minus_left(x[:cut]) * sign < -3.0
        assert right_minus_left(x[cut:]) * sign > 3.0
    centre = sounds["whoosh_long_b"]
    assert abs(right_minus_left(centre)) < 1.5


@pytest.mark.parametrize("length", [1.0, 2.2])
def test_riser_climbs_for_any_length_and_stops(length: float) -> None:
    x = synthesise(SoundSpec("riser_x_a", "riser", length, length - RISER_STOP_SEC))
    quarters = np.array_split(x[: round((length - RISER_STOP_SEC) * SR)], 4)
    levels = [_level(q) for q in quarters]
    assert all(b > a + 2.0 for a, b in itertools.pairwise(levels))
    peak = round((length - RISER_STOP_SEC) * SR)
    assert _level(x[peak - 480 : peak]) > _level(quarters[3]) - 1.0  # still full at the stop
    assert np.max(np.abs(x[-240:])) < 0.01

    def brightness(part: np.ndarray) -> float:
        power = np.abs(np.fft.rfft(part.mean(axis=1))) ** 2
        return float(np.sum(power * np.fft.rfftfreq(len(part), 1.0 / SR)) / np.sum(power))

    assert brightness(quarters[3]) > 2.0 * brightness(quarters[0])


def test_same_sound_every_time_and_variants_differ() -> None:
    a, b = CATALOGUE["tick_a"], CATALOGUE["tick_b"]
    assert np.array_equal(synthesise(a), synthesise(a))
    first, second = synthesise(a)[:, 0], synthesise(b)[:, 0]
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.9


def test_every_family_has_variants() -> None:
    families: dict[tuple[str, str, float], int] = {}
    for spec in CATALOGUE.values():
        key = (spec.kind, spec.movement, spec.length_sec)
        families[key] = families.get(key, 0) + 1
    assert min(families.values()) >= 2


@pytest.fixture()
def small_pack(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    names = ["tick_a", "hit_a"]
    monkeypatch.setattr(sfx_synth, "CATALOGUE", {n: CATALOGUE[n] for n in names})
    return names


def test_pack_is_written_once_and_reused(tmp_path: Path, small_pack: list[str]) -> None:
    sounds = ensure_designed_sfx(tmp_path)
    assert sorted(sounds) == sorted(small_pack)
    hit = sounds["hit_a"]
    rate, data = wavfile.read(hit.path)
    assert (rate, data.shape) == (SR, (round(hit.length_sec * SR), 2))
    assert hit.peak_sec == CATALOGUE["hit_a"].peak_sec
    assert hit.peak_db == pytest.approx(FILE_PEAK_DB, abs=0.05)
    assert hit.phone_db <= hit.rms_db + 0.1
    stamp = hit.path.stat().st_mtime_ns
    assert ensure_designed_sfx(tmp_path) == sounds
    assert hit.path.stat().st_mtime_ns == stamp
    assert [p.name for p in tmp_path.iterdir()] == [f"designed_v{sfx_synth.SFX_VERSION}"]


def test_damaged_or_old_pack_is_built_again(
    tmp_path: Path, small_pack: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    sounds = ensure_designed_sfx(tmp_path)
    sounds["tick_a"].path.write_bytes(b"short")
    again = ensure_designed_sfx(tmp_path)
    assert again["tick_a"].path.stat().st_size > 1000
    index = again["tick_a"].path.parent / "index.json"
    index.write_text(json.dumps({"version": -1, "sounds": {}}), encoding="utf-8")
    assert sorted(ensure_designed_sfx(tmp_path)) == sorted(small_pack)
    monkeypatch.setattr(sfx_synth, "SFX_VERSION", sfx_synth.SFX_VERSION + 1)
    newer = ensure_designed_sfx(tmp_path)
    assert newer["tick_a"].path.parent != again["tick_a"].path.parent
