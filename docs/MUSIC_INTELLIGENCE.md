# AI Music Intelligence & Sound Design (`docs/MUSIC_INTELLIGENCE.md`)

**Module:** `engine/music_intelligence/` + `engine/audio_intelligence/sound_design.py`

---

## 1. Local DSP Architecture (16 GB RAM / CPU Safe)

Instead of loading multi-gigabyte audio foundation models, Music Intelligence V2 decodes candidate audio into 22.05 kHz / 16 kHz mono float32 PCM via FFmpeg + Python `wave` and analyzes it with deterministic `numpy` / `scipy.signal` DSP:

1. **Spectral & Rhythm Features:**
   - Short-time RMS energy envelope (`100 ms` hops).
   - Onset flux + autocorrelation peak picking for `bpm_estimate` (`60–190 BPM`), `beat_timestamps`, and `downbeat_timestamps` (every 4th accented beat).
   - Spectral centroid (brightness), spectral rolloff, low-band energy ratio (`40–180 Hz` sub-bass drive), harmonic-to-percussive proxy (spectral flux smoothness vs transient crest), and dynamic range.
2. **12-Mood Classifier (`MusicMood`):**
   - `cinematic`, `emotional`, `dark`, `energetic`, `motivational`, `relaxed`, `suspenseful`, `romantic`, `playful`, `aggressive`, `inspirational`, `atmospheric`.
   - Produces normalized multi-label confidence scores `[0.0, 1.0]` and a primary/secondary mood pairing.
3. **Structural Segment Detection (`intro`, `build_up`, `drop`, `climax`, `breakdown`, `outro`):**
   - `build_up`: sustained positive slope in RMS energy and high-frequency onset density over `>= 1.5s`.
   - `drop`: rapid energy jump (`>= +4.5 dB` within `0.6s`) following a low-energy or build-up region, paired with low-band impulse.
   - `climax`: highest sustained energy plateau.
   - `breakdown`: localized energy dip preserving space for dialogue or slow-motion payoff.

---

## 2. Smart Footage-to-Music Compatibility Scoring

For every Reel, `analyze_footage_musical_profile()` extracts:
- Dominant genre & effective visual pace (`avg_motion`, `camera_motion_type`, scene cut density).
- Emotional arc (`entry_emotion` -> `peak_emotion` -> `exit_emotion`).
- Speech density (`speech_ratio`), ambient/engine presence (`engine_sound`, `ambient`, `laughter`), and target BPM window.

Each candidate track or music direction is scored across **7 weighted criteria**:

| Criterion | Weight | Signal Evaluated |
|---|---:|---|
| `mood_compatibility` | 0.22 | Cosine/dot alignment between track mood vector and footage mood profile |
| `genre_compatibility` | 0.16 | Genre affinity tags vs effective Reel genre |
| `bpm_suitability` | 0.16 | Gaussian distance of track BPM from footage ideal BPM range |
| `emotional_impact` | 0.14 | Alignment of track peak energy with visual climax intensity |
| `story_compatibility` | 0.12 | Presence of build-up/drop/outro matching the Reel's narrative arc |
| `beat_alignment_opportunities` | 0.10 | Beat timestamps falling near candidate scene transition windows |
| `speech_and_ambient_compatibility` | 0.10 | Penalizes harsh/dense tracks when dialogue or engine audio must remain clear |

Every recommendation outputs human-readable `selection_reasoning`.

---

## 3. Licensing Rules & Two Output Modes

1. **`clean_export` (Default when no user-licensed file is provided):**
   - Exports speech + preserved original audio + local synthesized SFX cues.
   - Never embeds copyrighted commercial tracks; attaches mood/BPM/cue-sheet metadata so the user can attach platform-licensed Instagram/YouTube audio in-app.
2. **`licensed_music_mix`:**
   - Triggered only when the user supplies their own audio file (`POST /api/projects/{id}/music/upload` or `--music-file`) and confirms usage rights (`music_license_verified=True`), OR picks a verified royalty-free local track.
   - Mixes music at user-tunable `music_intensity` (`0.0` to `1.0`) with **automatic speech-aware ducking** (`-10 dB` to `-14 dB` during dialogue/engine highlights) and brickwall `alimiter` peak safety (`-1.5 dBFS`).
