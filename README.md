# Fruit-Finder

Real-time detection and tracking of fruit (bananas, apples, grapes, blueberries,
pineapples, watermelons, …) in C++ with OpenCV. It is developed on ordinary video sources
first and designed to scale to high-frame-rate tracking with OptiTrack's Camera SDK.

See [PLAN.md](PLAN.md) for the architecture and phased roadmap.

**Status:** Phase 2 — frame sources, viewer, recording, and first fruit detectors (classical colour/shape and YOLOX).

## Platforms

Windows, Linux and macOS. Live OptiTrack capture (later phase) is Windows-only because the
Camera SDK is; everything else is cross-platform.

| OS | Presets | Dependencies from |
|---|---|---|
| Windows 10/11 x64 | `msvc-debug`, `msvc-release` | vcpkg ([vcpkg.json](vcpkg.json)) |
| Linux (Ubuntu 24.04+) | `linux-debug`, `linux-release` | distro packages (apt) |
| macOS 13+ | `macos-debug`, `macos-release` | vcpkg ([vcpkg.json](vcpkg.json)) |

[CI](.github/workflows/ci.yml) builds and tests all three on every push.

With vcpkg, no separate OpenCV install is needed: it is built on the first configure.
That first build is slow (about 50 minutes on the development machine); later builds
reuse vcpkg's binary cache.

## Build — Windows

Requires Visual Studio 2022 or 2026 with the **Desktop development with C++** workload
(includes MSVC, CMake, Ninja and vcpkg).

Open a **Developer PowerShell for VS** (Start menu), which puts `cmake`, `ninja`, `cl` and
the bundled `vcpkg` on the PATH and sets `VCPKG_ROOT`. Then, from the repo root:

```powershell
cmake --preset msvc-release
cmake --build --preset msvc-release
ctest --preset msvc-release
```

Use `msvc-debug` for a debug build. Build output goes to `build/<preset>/`. Visual Studio
and VS Code (with the CMake Tools extension) can also open the folder and use the presets.

## Build — Linux

Uses the distribution's OpenCV and GoogleTest packages (no vcpkg). Requires CMake ≥ 3.25
and GCC 12+ or Clang 15+. On Ubuntu/Debian:

```sh
sudo apt install build-essential cmake ninja-build libopencv-dev libgtest-dev
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release
```

## Build — macOS

Requires Xcode 15+ command line tools, CMake ≥ 3.25, Ninja and a vcpkg checkout:

```sh
brew install cmake ninja pkg-config
git clone https://github.com/microsoft/vcpkg ~/vcpkg && ~/vcpkg/bootstrap-vcpkg.sh
export VCPKG_ROOT=~/vcpkg
cmake --preset macos-release
cmake --build --preset macos-release
ctest --preset macos-release
```

Allow your terminal to use the camera (System Settings → Privacy & Security → Camera)
before running the viewer.

## Run

```powershell
.\build\msvc-release\fruitfinder.exe                       # webcam 0
.\build\msvc-release\fruitfinder.exe --source=synthetic    # built-in synthetic fruit scene
```

On Linux/macOS: `./build/linux-release/fruitfinder` (or `macos-release`). Run with
`--help` for every option.

### Frame sources (`--source=`)

| Source | Example | Notes |
|---|---|---|
| `webcam[:N]` | `webcam:0` | Live camera. `--backend`, `--width`, `--height`, `--camera_fps` |
| `video:PATH` | `video:clips/apples.mp4` | Timestamps = frame index / file fps |
| `images:DIR` | `images:shots/` | Natural filename order; `--images_fps` (default 30) |
| `replay:DIR` | `replay:recordings/rec_20261122_183210` | Exact original timestamps and frame ids |
| `synthetic[:SCENE]` | `synthetic:config/scenes/highspeed_mono.yaml` | Generated fruit with exact ground truth |

A bare path or number is guessed (number = webcam, folder with `recording.yaml` = replay,
other folder = images, `.yaml` = synthetic scene, other file = video).

### Detectors (`--detector=`)

| Value | What it is |
|---|---|
| `none` (default) | no detection |
| `classical` | colour + shape rules from the fruit catalog ([config/fruit_catalog.yaml](config/fruit_catalog.yaml), override with `--catalog=`). Colour frames only. Finds apple, orange, lemon, banana, grape, blueberry, watermelon on plain backgrounds; strawberries are reported as apples. |
| `dnn:config/models/yolox_s_coco.yaml` | YOLOX-S (COCO): banana, apple, orange. Accurate, ~220 ms/frame on a 4-core CPU |
| `dnn:config/models/yolox_nano_coco.yaml` | YOLOX-Nano (COCO): same classes, ~35 ms/frame, less accurate |
| `MODEL.onnx` | any YOLOX ONNX model with COCO classes at 640×640 |

The YOLOX models are not in git. Download them (Apache-2.0, checksums verified) with:

```powershell
cmake -P tools/download_models.cmake
```

With a synthetic source, `--eval` prints per-class precision/recall against the ground
truth when the run ends, e.g.:

```powershell
.\build\msvc-release\fruitfinder.exe --source=synthetic:config/scenes/fruit_mix.yaml --detector=classical --eval --headless --speed=0 --frames=300
```

`--build_info` prints how OpenCV was built (threads, SIMD), useful when checking speed.

All third-party components must be permissively licensed; see [THIRD_PARTY.md](THIRD_PARTY.md).

### Other options

| Option | Meaning |
|---|---|
| `--config=FILE` | Load defaults from a YAML file (see [config/default.yaml](config/default.yaml)); command-line options override it |
| `--speed=X` | Playback speed for file sources (`0` = as fast as possible) |
| `--loop` | Restart file sources at the end |
| `--mono` | Convert to 8-bit grayscale, like OptiTrack cameras |
| `--record=DIR` | Record every frame into `DIR` |
| `--record_dir=DIR` | Where the **r** key puts recordings (default `recordings/`) |
| `--ground_truth=FILE` | Synthetic sources: write per-frame ground truth CSV |
| `--frames=N` | Stop after N frames |
| `--headless` | No window; prints progress once a second |

### Viewer keys

| Key | Action |
|---|---|
| **q** / **Esc** | quit |
| **space** | pause / resume |
| **.** / **,** | step one frame forward / back (file sources) |
| **]** / **[** | seek one second forward / back (file sources) |
| **f** | toggle real-time / as-fast-as-possible playback |
| **r** | start / stop recording |
| **s** | save a snapshot PNG |
| **o** | toggle the info overlay |
| **g** | toggle ground-truth boxes (synthetic sources) |
| **h** | print key help |

### Synthetic scenes

Scenes are YAML files describing fruit shapes (ellipse, banana, cluster), colours and
motions (linear with wall bounces, circle, ballistic with gravity). Motion is analytic, so
ground truth is exact and identical at any simulated frame rate. Examples:
[fruit_mix.yaml](config/scenes/fruit_mix.yaml) (colour, 30 fps) and
[highspeed_mono.yaml](config/scenes/highspeed_mono.yaml) (1280×1024 grayscale, 500 fps,
motion blur, thrown fruit).

### Recording format

```
rec_YYYYMMDD_HHMMSS/
  recording.yaml   size, pixel format, nominal fps, source, frame count
  frames.csv       index,frame_id,camera,t_ns,file
  frames/00000000.png …   lossless 8-bit PNG
```

Recordings replay identically on any OS. PNG writing is too slow for live high-speed
capture; a faster raw format is planned for the high-rate phases.

## Layout

```
include/fruitfinder/   public headers (core, sources, io, viz)
src/core/              frame type, clock, FPS counter, pacer, logging
src/sources/           webcam, video, image folder, replay, synthetic sources
src/io/                recorder
src/detection/         fruit classes, classical + DNN detectors, evaluation
src/viz/               viewer window and overlays
src/app/               the fruitfinder executable and its config
config/                app config, fruit catalog, model configs, synthetic scenes
models/                downloaded ONNX models (not in git)
tools/                 helper scripts (model download)
tests/                 GoogleTest unit tests
```
