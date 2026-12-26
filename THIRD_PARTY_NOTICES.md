# Third-party notices

The MIT license in `LICENSE` covers this repository's own code and assets. Dependencies are not
included in this source repository; package managers download them, each under its own license.
The licenses below are as declared by the package versions inspected; check again when upgrading.
The lists cover notable direct and media-related dependencies, not every transitive one.

## Python

| Package | Declared license |
|---|---|
| FastAPI, Pydantic, pydantic-settings, PyYAML, Rich, Typer | MIT |
| faster-whisper, CTranslate2, ONNX Runtime | MIT |
| Uvicorn, psutil, PySceneDetect, PyAV (its own code), SciPy | BSD |
| NumPy | BSD-3-Clause and other permissive licenses |
| Pillow | MIT-CMU |
| OpenCV (opencv-python-headless) | Apache-2.0 |
| google-genai | Apache-2.0 |
| yt-dlp | Unlicense |

### Bundled native libraries in binary wheels

- The PyAV wheel (installed as a dependency of faster-whisper) contains FFmpeg libraries and
  codecs, including **x264 and x265, which are licensed under the GPL**. This source repository
  does not redistribute that wheel. If you package or distribute an application that includes it,
  GPL obligations may apply to what you ship.
- The OpenCV wheel contains its own FFmpeg library and further third-party components; see the
  `LICENSE-3RD-PARTY.txt` file installed with it.
- NumPy and SciPy wheels also bundle native libraries under their own terms.

## FFmpeg

FFmpeg and FFprobe are run as external programs that you install yourself. They are not included.
Their license (LGPL or GPL) depends on the build; builds with `libx264` are GPL.

## Frontend

| Package | Declared license |
|---|---|
| React, React DOM, three.js | MIT |
| Vite, Vitest, jsdom, Testing Library, @vitejs/plugin-react | MIT |
| TypeScript | Apache-2.0 |

## Models, fonts and media

- Whisper speech models are not included; faster-whisper downloads them when first needed.
- No fonts are included. Titles and captions use fonts installed with Windows.
- The sound effects in `assets/sfx/` are short synthesized tones and noise bursts; the code that
  generates them is in `engine/graphics/overlays.py`.
- **No music is included.** You are responsible for the rights to any music or footage you use.
