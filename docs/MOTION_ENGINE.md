# Motion engine: how a beat-locked timeline becomes an edited reel

This document is the contract between the parts. Data models: `app/models/motion.py` and the
"Motion engine" fields in `app/models/plan.py`. Styles: `engine/creative_director/edit_style.py`.

## Order of work

1. **Tracks** (`engine/media_intelligence/motion_track.py`): what happens inside every clip over time:
   where the subject is, how much it moves, what the camera does, where the view is blocked.
2. **Story cut** (`engine/reel_planner/story_cut.py`): chooses moments by looking at tracks and hits,
   lays them on the music's beat grid, sets speed curves. Falls back to `beat_planner` when it cannot.
3. **Finishing pass** (`engine/creative_director/finishing.py`): framing, camera, joins, punches,
   colour match, titles, cue sheet, music ride. Never changes a shot's length or order.
4. **Render**: shots that use motion go through `engine/motion/shot_renderer.py` frame by frame; the
   rest take the old FFmpeg path. Assembly stays as it is: hard cuts on exact frames.
5. **Picture QC** (`engine/quality_control/picture_qc.py`): measures the finished file.

## Invariants (break none)

- A shot's `output_duration_sec`, the cut frames and the total frame count come from the plan. The
  renderer delivers exactly `job.frame_count` frames and exactly that much audio.
- Beat lock: every shot is a whole number of beat units long; `beat_lock.hero_index` and
  `pinned_indices` are positions in `timeline_segments`; a pinned hit sits on a whole beat within 2 ms.
- `t` is timeline seconds from the shot's start. `x`,`y` are the window CENTRE in the upright source.
- A segment without motion fields must hash to the same cache key and render the same as before.
- New model fields have defaults. Old plan JSON keeps loading.
- Nothing is invented on screen: no claims about people, places, scores or dates that the user did
  not supply. Titles use the project name / hook text and brand fields only.
- Originals are read-only. No downloads. No heavy packages: numpy, scipy, OpenCV, Pillow, FFmpeg.
- Unmeasured means failed, never faked.

## Geometry

Upright source `sw x sh`. The zoom-1 window is the largest 9:16 rectangle: `wh = min(sh, sw*16/9)`,
`ww = wh*9/16`. At zoom `z` it is `ww/z x wh/z`, centred on `(x*sw, y*sh)`, moved inside the picture
if needed (after camera keys and drift; join moves and shake may leave the picture and then see a
mirrored border, which is hidden by motion blur).

Camera keys are interpolated with a monotone cubic (PCHIP) per channel; zoom is interpolated in log
space. One key = a locked-off frame. No keys = zoom 1, centre.

## Joins

Both halves live next to an ordinary hard cut. `direction` is the way the picture content travels.
`whip`: content accelerates off screen, the next shot arrives from the other side at the same speed
and settles. `push`: accelerating zoom in, next shot settles from a wider/closer start in the same
sense. `pull`: the reverse. `spin`: roll. `flash`: exposure lift peaking on the cut. `dip`: to black
and back. `shake`: a jolt. Speed at the cut must match on both sides, and real motion blur (averaged
sub-frames) carries it. Outside the half's `sec`, the picture is untouched.

## Interfaces

```python
# engine/media_intelligence/motion_track.py
TRACK_VERSION: str
def track_clips(assets: list[MediaAsset], workers: int = 3,
                progress: Callable[[int, int], None] | None = None,
                cancel_check: Callable[[], bool] | None = None) -> dict[str, MotionTrack]
def framing_quality(track: MotionTrack, start: float, end: float) -> float      # 0..1
def dead_share(track: MotionTrack, start: float, end: float) -> float            # 0..1

# engine/motion/camera.py
class CameraPath: # built once per shot
    def __init__(self, segment, duration_sec, fps, source_w, source_h): ...
    def matrices(self, times: np.ndarray, work: WorkWindow) -> np.ndarray      # n x 2 x 3
    def exposure(self, times: np.ndarray) -> np.ndarray                         # flash/dip gain
# engine/motion/shot_renderer.py
def render_motion_segment(job: SegmentJob, cache_dir: Path, encoder: str, ffmpeg_bin: str,
                          use_hwaccel: bool = True,
                          cancel_check: Callable[[], bool] | None = None) -> tuple[Path, bool]

# engine/motion/grade.py
def shot_stats(plan, asset_map, tracks) -> list[ShotStats]        # measured on the proxies
def match_shots(stats, strength, anchor: int | None) -> list[ColorMatch]
def bake_lut(asset, tone: ToneMapSettings, exposure_ev, match, look, cache_dir, ffmpeg_bin) -> Path

# engine/graphics/kinetic.py
@dataclass(frozen=True)
class KineticClip: path; start_frame; frames; x; y; width; height; still_path; ink_box
def render_title_clip(spec, brand, platforms, fps, out_dir, ffmpeg_bin) -> KineticClip
def render_caption_clips(captions, brand, platforms, fps, out_dir, ffmpeg_bin) -> list[KineticClip]
def clip_overlay_filters(cur_v, clips: list[tuple[int, KineticClip]], fps) -> tuple[list[str], str]

# engine/audio_intelligence/sfx_synth.py, cue_sheet.py
def ensure_designed_sfx(sfx_dir: Path) -> dict[str, DesignedSound]     # path, peak_sec, length
def build_cue_sheet(plan, style, sections, impacts) -> tuple[list[dict[str, float | str]], list[GainPoint]]
def render_cue_stem(cues, sounds, total_sec, out_path) -> Path         # 48 kHz stereo float WAV
def music_curve_filter(points: list[GainPoint]) -> str | None          # FFmpeg volume expression

# engine/reel_planner/story_cut.py
def plan_story_cut(assets, tracks, scenes, audio_analyses, grid, sections, drops, blocks,
                   target_duration_sec, style, export_fps=30, speech=None, blocked=None,
                   keep_ambience=False, pace=0, candidate_scores=None) -> BeatTimeline

# engine/creative_director/finishing.py
def finish_plan(plan, assets, tracks, style, audio_analyses, sections, seed=0) -> EditDecisionPlan

# engine/quality_control/picture_qc.py
def inspect_picture(video_path, plan, cut_times, fps, tracks=None, asset_map=None,
                    ffmpeg_bin="ffmpeg") -> PictureReport
```

## Taste (what "professional" means here)

- A clean hard cut on the beat is the default. A move joins shots only where it has a reason:
  into the hero, into a new section, or along motion both shots already have. Never two in a row.
- Whip direction follows the movement on screen (subject, object, camera), never at random.
- Speed: rush towards the contact, hang on it, come back. Real extra frames only (60 fps source may
  go to 0.5 in a 30 fps reel; a 30 fps source never goes below 1.0).
- The subject fills the frame when it matters. The head and any key object stay inside the picture.
- Neighbouring shots differ in size or angle. The same clip never twice in a row.
- Punch and shake only on real contacts and the drop. At most three flashes in any second.
- Type is big, few words, well kerned, moves once and settles; it never covers the face or the key object.
- Sound: every whoosh peaks on its cut; the drop gets sub, body and air; there is a breath before it.
