"""The two-stage render: assembly fallback, cleanup, and the checked second loudness pass."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from engine.quality_control.measured import LoudnessStats
from engine.rendering import two_stage as ts


def _plan(lufs: float = -14.0, peak: float = -1.0) -> NS:
    sd = NS(
        preserve_original_audio=True, music_output_mode="disabled", sfx_cues=[],
        dialogue_duck_windows=[], duck_ambient_during_speech=False, music_fade_in_sec=0.0,
        music_fade_out_sec=0.0, music_start_sec=0.0, normalize_lufs=lufs,
        true_peak_limit_db=peak, music_gain_db=None, music_intensity=0.0,
        music_license_verified=False, music_track_path=None,
    )  # fmt: skip
    return NS(
        sound_design=sd, timeline_segments=[], tone_map_operator="hable",
        tone_map_peak_nits=100.0, visual_effects=[], captions=NS(enabled=False),
        reel_id="reel1", revision=3,
    )  # fmt: skip


def _stats(lufs: float, peak: float) -> LoudnessStats:
    return LoudnessStats(integrated_lufs=lufs, true_peak_dbtp=peak, loudness_range_lu=3.0)


class _Fake:
    """Stands in for FFmpeg and the meters; every "encode" writes a file naming its call."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, work: Path, script: list[str],
        heard: list[LoudnessStats | None],
    ) -> None:  # fmt: skip
        self.calls: list[str] = []
        self.commands: list[list[str]] = []
        self.work = work
        self.final = work / "reel1_rev3.tmp.mp4"
        measured = iter(heard)

        def fake_run(cmd: list[str], _timeout: int) -> tuple[bool, str]:
            out = Path(cmd[-1])
            kind = "assembly" if out.suffix == ".mkv" else "finish"
            act = script[len(self.calls)]
            self.calls.append(f"{kind}/{cmd[cmd.index('-c:v') + 1]}:{act}")
            self.commands.append(cmd)
            out.write_text(f"call {len(self.calls)}", encoding="utf-8")  # as `ffmpeg -y` would
            return act == "ok", "" if act == "ok" else act

        layout = NS(jobs=[], total_duration=10.0, total_frames=300, fps=30, cut_times=[])
        monkeypatch.setattr(ts, "_run", fake_run)
        monkeypatch.setattr(ts, "plan_layout", lambda *_a, **_k: layout)
        monkeypatch.setattr(ts, "render_all_segments", lambda *_a, **_k: ([], 0))
        monkeypatch.setattr(ts, "build_timeline_filters", lambda _layout: ([], "v", "a"))
        monkeypatch.setattr(ts, "build_finish_filters", lambda cur, _fx: ([], cur))
        monkeypatch.setattr(ts, "build_overlay_filters", lambda cur, *_a: ([], cur))
        monkeypatch.setattr(ts, "prune_segment_cache", lambda *_a, **_k: 0)
        monkeypatch.setattr(ts, "measure_integrated_lufs", lambda _p, _f: -20.0)
        monkeypatch.setattr(ts, "measure_loudness", lambda _p, _f: next(measured))

    def render(self, plan: NS | None = None, encoder: str = "h264_nvenc") -> ts.TwoStageResult:
        return ts.render_two_stage(
            plan or _plan(), {}, [], None, {}, self.work / "cache", self.work, self.final,
            encoder, "ffmpeg",
        )  # fmt: skip

    def left(self) -> dict[str, str]:
        return {
            p.name: p.read_text(encoding="utf-8")
            for p in sorted(self.work.glob("reel1_rev3*"))
            if p.suffix != ".txt"
        }


def test_run_reports_a_timeout_as_a_failure() -> None:
    ok, err = ts._run([sys.executable, "-c", "import time; time.sleep(30)"], 1)
    assert not ok and "timed out" in err
    assert ts._run([sys.executable, "-c", "pass"], 30) == (True, "")


def test_assembly_keeps_float_audio_and_falls_back_after_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    heard = [_stats(-14.2, -1.6)]
    fake = _Fake(monkeypatch, tmp_path, ["timed out after 400 s", "ok", "ok"], heard)
    result = fake.render()
    assert fake.calls == [
        "assembly/h264_nvenc:timed out after 400 s", "assembly/libx264:ok", "finish/copy:ok",
    ]  # fmt: skip
    assert result.encoder_used == "libx264"
    for cmd in fake.commands[:2]:
        # Float, so a mix that sums past full scale reaches the limiter unclipped.
        assert cmd[cmd.index("-c:a") + 1] == "pcm_f32le"
    assert fake.left() == {"reel1_rev3.tmp.mp4": "call 3"}  # no assembly file left behind


@pytest.mark.parametrize(
    ("script", "message"),
    [
        (["boom", "boom"], "Assembly failed"),
        (["ok", "boom"], "Loudness finish failed"),
        (["ok", "timed out after 300 s"], "Loudness finish failed"),
    ],
)
def test_a_failed_render_leaves_no_assembly_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: list[str], message: str
) -> None:
    fake = _Fake(monkeypatch, tmp_path, script, [])
    with pytest.raises(RuntimeError, match=message):
        fake.render()
    assert not list(tmp_path.glob("*_assembly.mkv"))


def _finish_gains(fake: _Fake) -> list[float]:
    gains = []
    for cmd in fake.commands:
        if Path(cmd[-1]).suffix == ".mp4":
            chain = cmd[cmd.index("-af") + 1]
            gains.append(float(chain.split("volume=")[1].split("dB")[0]))
    return gains


def test_second_pass_replaces_the_first_only_when_it_measures_better(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # First pass 8 LU under the target; the second lands on it, inside the peak limit.
    heard = [_stats(-22.0, -1.4), _stats(-14.3, -1.2)]
    fake = _Fake(monkeypatch, tmp_path, ["ok", "ok", "ok"], heard)
    result = fake.render(encoder="libx264")
    assert fake.left() == {"reel1_rev3.tmp.mp4": "call 3"}
    assert _finish_gains(fake) == [6.0, 14.0] and result.applied_gain_db == 14.0


@pytest.mark.parametrize(
    ("second", "why"),
    [
        (_stats(-28.6, -0.8), "quieter than the first pass and now over the peak limit"),
        (_stats(-14.1, -0.4), "on target but over the peak limit, which the first pass was not"),
        (_stats(-23.5, -1.3), "further from the target"),
        (None, "could not be measured"),
    ],
)
def test_second_pass_that_is_no_better_is_thrown_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: LoudnessStats | None, why: str
) -> None:
    fake = _Fake(monkeypatch, tmp_path, ["ok", "ok", "ok"], [_stats(-23.0, -1.3), second])
    result = fake.render(encoder="libx264")
    assert fake.left() == {"reel1_rev3.tmp.mp4": "call 2"}, why
    assert result.applied_gain_db == 6.0  # what the delivered file really got


def test_a_first_pass_over_its_peak_is_replaced_by_a_pass_that_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    heard = [_stats(-14.0, -0.3), _stats(-15.2, -1.2)]
    fake = _Fake(monkeypatch, tmp_path, ["ok", "ok", "ok"], heard)
    fake.render(encoder="libx264")
    assert fake.left() == {"reel1_rev3.tmp.mp4": "call 3"}  # the peak limit comes first
    chain = fake.commands[2][fake.commands[2].index("-af") + 1]
    limit = float(chain.split("limit=")[1].split(":")[0])
    assert limit == pytest.approx(10.0 ** ((-2.0 - 0.7 - 0.3) / 20.0), abs=1e-4)  # ceiling lowered


@pytest.mark.parametrize("failure", ["boom", "timed out after 300 s"])
def test_a_failed_second_pass_keeps_the_good_first_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    fake = _Fake(monkeypatch, tmp_path, ["ok", "ok", failure], [_stats(-22.0, -1.4)])
    result = fake.render(encoder="libx264")
    assert fake.left() == {"reel1_rev3.tmp.mp4": "call 2"}
    assert result.applied_gain_db == 6.0


@pytest.mark.parametrize("first", [_stats(-70.0, -64.0), _stats(-69.0, -40.0), None])
def test_silence_and_an_unmeasured_file_get_no_second_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: LoudnessStats | None
) -> None:
    # The meter reads silence as -70: "56 LU short" there is not something gain can fix.
    fake = _Fake(monkeypatch, tmp_path, ["ok", "ok"], [first])
    fake.render(encoder="libx264")
    assert fake.calls == ["assembly/libx264:ok", "finish/copy:ok"]


def test_a_file_already_on_target_gets_no_second_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _Fake(monkeypatch, tmp_path, ["ok", "ok"], [_stats(-14.6, -1.1)])
    fake.render(encoder="libx264")
    assert len(fake.calls) == 2
    chain = fake.commands[1][fake.commands[1].index("-af") + 1]
    assert ":latency=1" in chain  # the limiter gives its look-ahead back: sound stays on picture


def test_the_real_finish_keeps_sounds_on_their_frame(tmp_path: Path) -> None:
    """With FFmpeg itself: the limiter used to deliver every sound 5 ms late."""
    import subprocess

    import numpy as np

    from tests.fixtures.media_factory import ensure_ffmpeg_available

    ffmpeg, sr, clicks = ensure_ffmpeg_available(), 48000, (1.0, 2.0)
    mono = 0.002 * np.sin(2 * np.pi * 220.0 * np.arange(3 * sr) / sr)
    for at in clicks:
        mono[int(at * sr) : int(at * sr) + 48] += 0.5
    raw = tmp_path / "mix.f32"
    raw.write_bytes(np.repeat(mono.astype(np.float32)[:, None], 2, axis=1).tobytes())
    assembly = tmp_path / "reel_assembly.mkv"
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=s=160x284:r=30:d=3",
        "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", str(raw),
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "pcm_f32le", "-shortest", str(assembly),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, timeout=120, shell=False)
    final = tmp_path / "reel.tmp.mp4"
    plan = NS(reel_id="reel", sound_design=NS(normalize_lufs=-14.0, true_peak_limit_db=-1.0))
    ts._finish_loudness(plan, assembly, final, ffmpeg)  # type: ignore[arg-type]
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(final), "-map", "0:a:0",
        "-f", "f32le", "-ac", "1", "-ar", str(sr), "-",
    ]  # fmt: skip
    done = subprocess.run(cmd, check=True, capture_output=True, timeout=120, shell=False)
    heard = np.abs(np.frombuffer(done.stdout, dtype=np.float32))
    assert len(heard) == pytest.approx(3 * sr, abs=sr // 20)  # nothing cut off the end
    for at in clicks:
        lo = int((at - 0.05) * sr)
        window = heard[lo : lo + sr // 10]
        onset = (lo + int(np.argmax(window > 0.5 * window.max()))) / sr
        assert onset == pytest.approx(at, abs=0.001)
    assert not list(tmp_path.glob("*.corr.mp4"))  # the second pass never leaves its file
