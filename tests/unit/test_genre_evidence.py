"""What may choose a genre: words really said or typed, or a signal of the genre's own."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.models.media import (
    AcousticEvent,
    AudioAnalysis,
    AudioWord,
    ImpactMoment,
    MediaAsset,
    MediaType,
    SceneSegment,
    TranscriptSegment,
)
from engine.audio_intelligence.impacts import MAX_IMPACTS
from engine.genre_detection.classifier import classify_project_genres
from engine.genre_detection.registry import GenreProfile, GenreRegistry
from engine.genre_detection.strikes import isolated_strikes, strike_cue

REGISTRY = GenreRegistry.load_from_directory(Path("config/genres"))
GENERIC = ["high_motion", "bright_outdoor", "high_sharpness"]
BAT = [2.0, 5.5, 9.0]


def _hit(at: float, peak: float = -3.0, sharp: float = 0.85) -> ImpactMoment:
    return ImpactMoment(time_sec=at, strength=0.8, peak_db=peak, sharpness=sharp)


def _said(text: str, prob: float) -> TranscriptSegment:
    words = [AudioWord(word=w, start_sec=1.0, end_sec=2.0, probability=prob) for w in text.split()]
    return TranscriptSegment(start_sec=1.0, end_sec=9.0, text=text, words=words)


def _footage(
    clips: int = 6, hits: list[float] | None = None, tags: list[str] | None = None,
    said: list[TranscriptSegment] | None = None, sounds: dict[str, float] | None = None,
) -> tuple[list[MediaAsset], list[SceneSegment], list[AudioAnalysis]]:  # fmt: skip
    """``clips`` camera-named clips of 10 s; everything given is in every clip (speech: first)."""
    assets, scenes, audio = [], [], []
    for i in range(clips):
        aid = f"a{i}"
        assets.append(MediaAsset(
            asset_id=aid, project_id="p", source_path=f"C:/f/IMG_{i}.mp4", filename=f"IMG_{i}.mp4",
            sha256_prefix="x", file_size_bytes=1, media_type=MediaType.VIDEO, duration_sec=10.0,
        ))  # fmt: skip
        scenes.append(SceneSegment(scene_id=f"s{i}", asset_id=aid, start_sec=0.0, end_sec=10.0,
                                   visual_tags=GENERIC if tags is None else tags))  # fmt: skip
        events, t = [], 0.0
        for kind, share in (sounds or {"speech": 0.5, "ambient": 0.5}).items():
            end = t + 10.0 * share
            events.append(AcousticEvent(event_type=kind, start_sec=t, end_sec=end, confidence=0.8))
            t = end
        audio.append(AudioAnalysis(
            asset_id=aid, rms_db=-32.0, acoustic_events=events,
            impact_events=[_hit(h) for h in hits or []],
            transcript_segments=(said or []) if i == 0 else [],
        ))  # fmt: skip
    return assets, scenes, audio


def _genre(name: str = "", **kw: object) -> str:
    assets, scenes, audio = _footage(**kw)  # type: ignore[arg-type]
    return classify_project_genres(REGISTRY, assets, scenes, audio, project_name=name).primary_genre


def test_cricket_nets_with_garbled_speech_are_sports_whatever_the_project_is_called() -> None:
    # The real case: bat hits, generic tags, and noise transcribed as "flight", "today", "guest".
    garbage = [_said("aake jaake flight apate today guest", 0.4)]
    for name in ("", "Single Reel Studio", "One More Turn", "Cricket Net Session"):
        assets, scenes, audio = _footage(hits=BAT, said=garbage)
        got = classify_project_genres(REGISTRY, assets, scenes, audio, project_name=name)
        assert got.primary_genre == "sports", name
        assert got.scores["sports"] >= got.scores["travel"] + 0.2
        assert not any("flight" in line for line in got.evidence)


def test_words_nobody_said_do_not_count_and_one_real_word_is_chance() -> None:
    assert _genre(said=[_said("flight to the mountain beach trail", 0.4)]) == "mixed"
    assert _genre(said=[_said("we had a good flight back then", 0.95)]) == "mixed"
    assert _genre(said=[_said("we took a trip to the mountain", 0.95)]) == "travel"


def test_one_word_said_again_and_again_is_a_topic() -> None:
    def talk(topic: int, other: int) -> list[TranscriptSegment]:
        lines = ["love this bike so much"] * topic + ["what a lovely little road"] * other
        return [_said(line, 0.95) for line in lines]

    assert _genre(said=talk(3, 3)) == "motovlogging"
    assert _genre(said=talk(2, 0)) == "mixed"  # twice is still chance
    assert _genre(said=talk(3, 40)) == "mixed"  # three times in a long talk is, too
    # Repeating it inside one sentence is one mention.
    assert _genre(said=[_said("bike and bike and bike", 0.95)]) == "mixed"


def test_speech_the_transcriber_is_unsure_of_is_still_somebody_talking() -> None:
    # Whisper gives clear Hindi about 0.5-0.6 per word: too unsure for keywords, but talk.
    hindi = [_said("आज हम बात करेंगे अपने काम के बारे में", 0.55)]
    sounds = {"speech": 0.9, "ambient": 0.1}
    talker = _genre(clips=1, tags=["face_present", "high_sharpness"], said=hindi, sounds=sounds)
    assert talker == "podcast_interview"


def test_what_the_user_wrote_names_the_genre() -> None:
    assert _genre("Cricket Net Session") == "sports"
    assert _genre("Summer trip") == "travel"
    assert _genre("Summer trip", hits=BAT) == "travel"  # their word beats a guess from sound
    assert _genre("Single Reel Studio") == "mixed"


@pytest.mark.parametrize("sounds", [
    {"ambient": 1.0}, {"music": 1.0}, {"speech": 1.0}, {"silence": 1.0}, {"high_energy": 1.0},
])  # fmt: skip
def test_cues_every_clip_carries_never_choose_a_genre(sounds: dict[str, float]) -> None:
    assert _genre(sounds=sounds) == "mixed"


def test_a_genres_own_signal_still_chooses_it() -> None:
    assert _genre(sounds={"engine_sound": 0.7, "ambient": 0.3}) == "motovlogging"
    talking = {"speech": 0.9, "ambient": 0.1}
    assert _genre(tags=["face_present"], sounds=talking) in {"podcast_interview", "vlog"}
    assert _genre(tags=["face_present"], sounds={"ambient": 1.0}) == "mixed"  # nobody talks


def test_a_custom_genre_wins_on_its_own_cue_or_keyword() -> None:
    fpv = GenreProfile(
        genre_id="fpv",
        display_name="FPV",
        keywords=["drone"],
        acoustic_cues={"engine_sound": 0.9},
        visual_cues={"high_motion": 1.0},
    )
    registry = GenreRegistry({**REGISTRY.profiles, "fpv": fpv})
    assets, scenes, audio = _footage(sounds={"engine_sound": 1.0}, tags=["high_motion"])
    assert classify_project_genres(registry, assets, scenes, audio).primary_genre == "fpv"
    assets, scenes, audio = _footage()
    named = classify_project_genres(registry, assets, scenes, audio, project_name="Drone footage")
    assert named.primary_genre == "fpv"


def _strikes(events: list[ImpactMoment], tags: list[str] | None = None, rms: float = -32.0) -> int:
    clip = AudioAnalysis(asset_id="a0", rms_db=rms, impact_events=events)
    scene = SceneSegment(scene_id="s0", asset_id="a0", start_sec=0.0, end_sec=60.0,
                         visual_tags=GENERIC if tags is None else tags)  # fmt: skip
    return len(isolated_strikes(clip, [scene]))


def test_a_strike_is_loud_sharp_and_alone_in_a_moving_picture() -> None:
    assert _strikes([_hit(t) for t in BAT]) == 3
    assert _strikes([_hit(t, peak=-20.0) for t in BAT]) == 0  # quiet clicks
    assert _strikes([_hit(t, sharp=0.4) for t in BAT]) == 0  # dull thuds, music
    assert _strikes([_hit(t) for t in BAT], rms=-12.0) == 0  # no louder than the clip itself
    assert _strikes([_hit(t) for t in BAT], tags=["high_sharpness"]) == 0  # camera on a tripod
    assert _strikes([_hit(0.5 * k) for k in range(20)]) == 0  # hammering, drums, clapping
    # A faint click next to a hit does not hide it; an equally loud one does.
    assert _strikes([_hit(5.0), _hit(5.4, peak=-25.0)]) == 1
    assert _strikes([_hit(5.0), _hit(5.4)]) == 0


def test_a_cut_off_impact_list_is_not_read_as_isolated_hits() -> None:
    # Steady hammering keeps only its strongest blows, which then look far apart.
    assert _strikes([_hit(1.4 * k) for k in range(MAX_IMPACTS)]) == 0
    assert _strikes([_hit(1.4 * k) for k in range(MAX_IMPACTS - 1)]) == MAX_IMPACTS - 1


def test_strikes_must_run_through_the_footage() -> None:
    _assets, scenes, audio = _footage(clips=10, hits=BAT)
    assert strike_cue(audio, scenes) == 1.0
    for having, expected in ((4, 1.0), (3, 0.75), (2, 0.0), (0, 0.0)):
        some = [a if i < having else a.model_copy(update={"impact_events": []})
                for i, a in enumerate(audio)]  # fmt: skip
        assert strike_cue(some, scenes) == pytest.approx(expected)
    assert strike_cue([], []) == 0.0


def test_talk_is_limited_to_what_the_transcriber_heard() -> None:
    noisy = {"speech": 0.9, "ambient": 0.1}  # the label is only a frequency band
    face = ["face_present", "high_motion"]
    one_word = TranscriptSegment(start_sec=1.0, end_sec=2.0, text="uh")
    assert _genre(tags=face, sounds=noisy, said=[one_word]) == "mixed"
    # Transcribed, and nobody spoke at all: a language was guessed but nothing written.
    assets, scenes, audio = _footage(tags=face, sounds=noisy)
    heard_nobody = [a.model_copy(update={"language": "en"}) for a in audio]
    got = classify_project_genres(REGISTRY, assets, scenes, heard_nobody)
    assert got.primary_genre == "mixed"
    # Words written over music are not talk either.
    garbled = [_said("aake jaake", 0.4)]
    assert _genre(clips=1, tags=["face_present"], said=garbled, sounds={"music": 1.0}) == "mixed"
    # Never transcribed: the label is all there is.
    assert _genre(tags=face, sounds=noisy) in {"podcast_interview", "vlog"}


def test_a_trace_of_a_genres_signal_is_not_enough() -> None:
    # Clear distances from the limits, so that they can still be tuned.
    for engine, expected_genre in ((0.02, "mixed"), (0.25, "motovlogging")):
        sounds = {"engine_sound": engine, "speech": 0.9 - engine, "ambient": 0.1}
        assert _genre(sounds=sounds) == expected_genre
    assets, scenes, audio = _footage(clips=20, sounds={"speech": 0.9, "ambient": 0.1})
    for faces, expected in ((2, {"mixed"}), (6, {"podcast_interview", "vlog"})):
        some = [
            s.model_copy(update={"visual_tags": ["face_present"]}) if i < faces else s
            for i, s in enumerate(scenes)
        ]
        got = classify_project_genres(REGISTRY, assets, some, audio)
        assert got.primary_genre in expected, faces


def test_names_of_clips_count_and_names_of_songs_do_not() -> None:
    assets, scenes, audio = _footage()
    named = [
        a.model_copy(update={"filename": f"cricket_match_{i}.mp4"}) for i, a in enumerate(assets)
    ]
    assert classify_project_genres(REGISTRY, named, scenes, audio).primary_genre == "sports"
    # A song with cover art is probed as video, so the extension has to tell.
    song = assets[0].model_copy(update={"asset_id": "song", "filename": "Track 1.MP3"})
    got = classify_project_genres(REGISTRY, [*assets, song], scenes, audio)
    assert got.primary_genre == "mixed"


def test_each_limit_of_a_strike_matters_alone() -> None:
    # Quiet clicks far above an even quieter clip, and blows a little under a second apart.
    assert _strikes([_hit(t, peak=-25.0) for t in BAT], rms=-50.0) == 0
    assert _strikes([_hit(0.9 * k) for k in range(20)]) == 0
    assert _strikes([_hit(1.1 * k) for k in range(20)]) == 20


def test_strikes_belong_to_their_own_clip_and_moment() -> None:
    _assets, scenes, audio = _footage(clips=6, hits=BAT)
    # The hits are in still clips; other clips move but are silent.
    still = [
        s.model_copy(update={"visual_tags": ["high_sharpness"]}) if i < 4 else s
        for i, s in enumerate(scenes)
    ]
    silent = [
        a if i < 4 else a.model_copy(update={"impact_events": []}) for i, a in enumerate(audio)
    ]
    assert strike_cue(silent, still) == 0.0
    # Within one clip: hits while the camera stands still, movement only afterwards.
    first = SceneSegment(scene_id="x", asset_id="a0", start_sec=0.0, end_sec=9.5, visual_tags=[])
    later = first.model_copy(
        update={"scene_id": "y", "start_sec": 9.5, "end_sec": 20.0, "visual_tags": GENERIC}
    )
    assert isolated_strikes(audio[0], [first, later]) == []


def test_a_few_bangs_are_not_a_sport() -> None:
    _assets, scenes, audio = _footage(clips=1, hits=BAT)
    assert strike_cue(audio, scenes) == 0.0  # three bangs in one clip
    _assets, scenes, audio = _footage(clips=6, hits=[5.0])
    assert strike_cue(audio, scenes) == 0.0  # one door slam in every clip


def test_sound_that_cannot_hold_strikes_does_not_water_them_down() -> None:
    _assets, scenes, audio = _footage(clips=10, hits=BAT)
    audio = [
        a if i < 4 else a.model_copy(update={"impact_events": []}) for i, a in enumerate(audio)
    ]
    assert strike_cue(audio, scenes) == 1.0
    songs = [audio[9].model_copy(update={"asset_id": f"song{i}"}) for i in range(8)]
    assert strike_cue([*audio, *songs], scenes) == 1.0  # music files have no picture


def test_a_cut_off_list_is_recognised_when_the_sound_ends_before_the_picture() -> None:
    dense = [_hit(0.5 * k) for k in range(55)] + [_hit(t) for t in (40.0, 45.0, 50.0, 55.0)]
    sound = AcousticEvent(event_type="ambient", start_sec=0.0, end_sec=59.98, confidence=0.8)
    clip = AudioAnalysis(
        asset_id="a0", rms_db=-32.0, acoustic_events=[sound], impact_events=dense
    )  # 59 hits: the limit for 59.98 s of sound, one short of it for 60 s of picture
    scene = SceneSegment(
        scene_id="s0", asset_id="a0", start_sec=0.0, end_sec=60.0, visual_tags=GENERIC
    )
    assert isolated_strikes(clip, [scene]) == []


def test_one_long_recording_is_judged_by_all_its_hits() -> None:
    # A whole net session in one file has more hits than a short clip may store.
    clip = AudioAnalysis(asset_id="a0", rms_db=-32.0)
    scene = SceneSegment(
        scene_id="s0", asset_id="a0", start_sec=0.0, end_sec=120.0, visual_tags=GENERIC
    )
    session = clip.model_copy(update={"impact_events": [_hit(2.0 * k) for k in range(55)]})
    assert strike_cue([session], [scene]) == 1.0
    # As many hits as seconds means the list was cut off: the gaps in it mean nothing.
    rattle = [_hit(0.4 * k) for k in range(116)] + [_hit(t) for t in (60.0, 70.0, 80.0, 90.0)]
    cut_off = clip.model_copy(update={"impact_events": rattle})
    assert isolated_strikes(cut_off, [scene]) == []
    complete = clip.model_copy(update={"impact_events": rattle[1:]})
    assert len(isolated_strikes(complete, [scene])) == 4
