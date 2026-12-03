# Fruit-Finder

Real-time detection and tracking of fruit (bananas, apples, grapes, blueberries,
pineapples, watermelons, …) in C++ with OpenCV. It is developed on ordinary video sources
first and designed to scale to high-frame-rate tracking with OptiTrack's Camera SDK.

See [PLAN.md](PLAN.md) for the architecture and phased roadmap.

**Status:** Phase 6 in progress — frame sources, viewer, fast raw recording, fruit detectors (classical colour/shape and YOLOX), multi-object tracking, a threaded high-rate pipeline, and an (untested) OptiTrack camera source.

## Platforms

Windows, Linux and macOS. Live OptiTrack capture (later phase) is Windows-only because the
Camera SDK is; everything else is cross-platform.

| OS | Presets | Dependencies from |
|---|---|---|
| Windows 10/11 x64 | `msvc-debug`, `msvc-release` | vcpkg ([vcpkg.json](vcpkg.json)) |
| Linux (Ubuntu 24.04+) | `linux-debug`, `linux-release` | distro packages (apt) |
| macOS 13+ | `macos-debug`, `macos-release` | vcpkg ([vcpkg.json](vcpkg.json)) |
| macOS 13+ | `macos-brew-debug`, `macos-brew-release` | Homebrew (faster first build, not covered by CI) |

[CI](.github/workflows/ci.yml) builds and tests all three, automatically on every push to `main`; on other branches start it by hand (GitHub Actions tab, "Run workflow").

With vcpkg, no separate OpenCV install is needed: it is built on the first configure.
That first build is slow (about 50 minutes on the development machine); later builds
reuse vcpkg's binary cache.

## Quick start — Windows

Needs Visual Studio 2022 or 2026, or the Visual Studio Build Tools, with the **Desktop
development with C++** workload (it supplies the compiler, CMake and vcpkg). A separate
[CMake](https://cmake.org/download/) install on PATH is used if present, but is not
needed. One command from any terminal builds everything and starts fruit tracking:

```powershell
tools\run.cmd
```

It runs your CMake with its Visual Studio generator (preset `vs`), which finds the MSVC
compiler by itself, so no Developer PowerShell, `vcvars` or Ninja is needed. It uses
Visual Studio's bundled vcpkg (or `VCPKG_ROOT` if set), builds `RelWithDebInfo`, and opens
the viewer on a synthetic scene of fruit crossing paths with a detector and the tracker.
The detector is YOLOX-S (COCO model: banana, apple and orange; downloaded on first use).
Our own fruit model (`-Detector fruit-colour`, YOLOX-Tiny trained on real photos of 9
fruit; see [training/README.md](training/README.md)) knows more fruit but misses too much
on real webcam scenes to be the default yet. With Visual Studio 2026, CMake must be 4.2 or
newer.
The first build compiles OpenCV (about 50 minutes); after that it only rebuilds what
changed. Common variations:

```powershell
tools\run.cmd -Webcam                                   # live webcam 0 (async: smooth view, detector beside it)
tools\run.cmd -Webcam -Sync                             # one detection per shown frame (~3 fps with YOLOX-S on a CPU)
tools\run.cmd -Webcam -Detector fruit-colour            # our 9-fruit model (models\fruit_colour_tiny.onnx) instead of YOLOX-S
tools\run.cmd -Webcam -Detector classical               # colour rules: all 10 classes, fast, easily fooled by real scenes
tools\run.cmd -Source video:clips/apples.mp4 --tracks_csv=tracks.csv
tools\run.cmd -Source synthetic:config/scenes/tracking_occlusion.yaml -Eval -Headless -Frames 600
```

Options: `-Source`, `-Webcam`, `-Detector` (`auto` (default: `yolox-s`), `fruit-colour` (our colour model),
`yolox-s`, `yolox-nano`, `fruit` (our grey-capable model, once trained), `classical`,
`oracle`, `none` or any `--detector=` value), `-Eval`, `-Headless`, `-Frames N`, `-Preset`
(`vs-release`, `vs-debug`, or the Ninja presets `msvc-release`/`msvc-debug`), `-Rebuild`,
`-NoBuild`, `-Test` (run the unit tests instead), `-Sync`; any other `--option` goes
straight to `fruitfinder`. Live sources (webcam, `net:`, `optitrack`) run the async
pipeline (`--async`, see *High-rate pipeline*): YOLOX-S takes about 0.3 s per frame on a
4-core CPU, so the tracker follows the fruit between detections at the camera's frame rate
(webcam: ~27 fps instead of ~3). The async viewer has the sliders and the q, v, c, o, g, h, z
keys; `-Sync` gives the synchronous viewer with every key (pause, record, snapshot).
Files and synthetic scenes always run synchronously (every frame in order, repeatable
scores). The executables are in `build\vs\RelWithDebInfo\` (`Debug\` for
`vs-debug`); the examples further down use `build\msvc-release\`, so swap in that folder.
`tools\run.ps1` is the same script, for shells whose execution policy allows it. Press
Esc or `q` in the viewer to stop.

### First checks

After the first build, these confirm everything works (all were run on a fresh clone):

```powershell
tools\run.cmd -Test -NoBuild                                    # unit tests (one skips until the YOLOX models are downloaded)
tools\run.cmd -NoBuild                                          # viewer: synthetic fruit, YOLOX-S (downloaded on first use), tracker
tools\run.cmd -NoBuild -Detector classical -Eval -Headless -Frames 300   # no window, prints detection and tracking scores
tools\run.cmd -NoBuild -Eval -Headless -Frames 60               # same with YOLOX-S (no lemons: not a COCO class)
tools\run.cmd -NoBuild -Headless -Frames 90 --record=recordings/check1
tools\run.cmd -NoBuild -Source replay:recordings/check1 -Headless --tracks_csv=tracks.csv
tools\run.cmd -NoBuild -Webcam                                  # your webcam, live
```

If the webcam opens but reports *No frames received*, another app may be using the
camera, or camera access may be off (Settings → Privacy & security → Camera, including
*Let desktop apps access your camera*).

To set up training and check the whole training chain on your PC (no GPU needed for the
check), see [training/README.md](training/README.md), step 0.

## Build — Windows

Requires Visual Studio 2022 or 2026 with the **Desktop development with C++** workload
(includes MSVC, CMake, Ninja and vcpkg).

**With a standalone CMake** (any terminal; CMake ≥ 4.2 for Visual Studio 2026): set
`VCPKG_ROOT` to a vcpkg checkout or to Visual Studio's own, then use the `vs` presets:

```powershell
$env:VCPKG_ROOT = "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\vcpkg"
cmake --preset vs
cmake --build --preset vs-release
ctest --preset vs-release
```

**With Ninja** (faster incremental builds): open a **Developer PowerShell for VS** (Start menu), which puts `cmake`, `ninja`, `cl` and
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

**Faster alternative: Homebrew's OpenCV.** The vcpkg route compiles OpenCV from source
on the first configure. The `macos-brew-*` presets use Homebrew's prebuilt OpenCV and
GoogleTest instead, so the first build takes about a minute. Homebrew's versions are not
pinned and CI does not build this way, so use `macos-release` if something looks off:

```sh
brew install cmake ninja opencv googletest
cmake --preset macos-brew-release
cmake --build --preset macos-brew-release
ctest --preset macos-brew-release
./build/macos-brew-release/fruitfinder --source=webcam --detector=classical --track --async
```

Allow your terminal to use the camera (System Settings → Privacy & Security → Camera)
before running the viewer.

## Run

```powershell
.\build\msvc-release\fruitfinder.exe                       # webcam 0
.\build\msvc-release\fruitfinder.exe --source=synthetic    # built-in synthetic fruit scene
```

On Linux/macOS: `./build/linux-release/fruitfinder` (or `macos-release`, `macos-brew-release`). Run with
`--help` for every option.

### Frame sources (`--source=`)

| Source | Example | Notes |
|---|---|---|
| `webcam[:N]` | `webcam:0` | Live camera. `--backend`, `--width`, `--height`, `--camera_fps` |
| `video:PATH` | `video:clips/apples.mp4` | Timestamps = frame index / file fps |
| `images:DIR` | `images:shots/` | Natural filename order; `--images_fps` (default 30) |
| `replay:DIR` | `replay:recordings/rec_20261122_183210` | Exact original timestamps and frame ids |
| `synthetic[:SCENE]` | `synthetic:config/scenes/highspeed_mono.yaml` | Generated fruit with exact ground truth |
| `optitrack[:SERIAL]` | `optitrack:12345` | OptiTrack camera, 8-bit grayscale with hardware timestamps (Windows, needs the Camera SDK build; see below) |
| `net:HOST:PORT` | `net:192.168.1.20:9871` | Live frames from `fruitfinder --serve=PORT` on another machine (see *Streaming frames between machines*) |

A bare path or number is guessed (number = webcam, folder with `recording.yaml` = replay,
other folder = images, `.yaml` = synthetic scene, other file = video).

### Detectors (`--detector=`)

| Value | What it is |
|---|---|
| `none` (default) | no detection |
| `classical` | colour + shape rules from the fruit catalog ([config/fruit_catalog.yaml](config/fruit_catalog.yaml), override with `--catalog=`). Colour frames only. Finds apple, orange, lemon, banana, grape, blueberry, watermelon on plain backgrounds; strawberries are reported as apples. |
| `dnn:config/models/yolox_s_coco.yaml` | YOLOX-S (COCO): banana, apple, orange. Accurate, ~220 ms/frame on a 4-core CPU |
| `dnn:config/models/yolox_nano_coco.yaml` | YOLOX-Nano (COCO): same classes, ~35 ms/frame, less accurate |
| `dnn:config/models/fruit_colour_tiny.yaml` | our YOLOX-Tiny trained on the CPU on Open Images photos: 9 fruit (no blueberry), colour only, ~60 ms/frame. mAP 0.49 / AP50 0.63 on held-out photos; strawberry weak (AP50 0.19). Not downloadable — you train it (see [training/README.md](training/README.md)) |
| `dnn:config/models/fruit_yolox_s.yaml` | custom YOLOX for all 10 fruit, colour + grayscale — you train it (see [training/README.md](training/README.md)) |
| `MODEL.onnx` | any YOLOX ONNX model with COCO classes at 640×640 |
| `background` | anything that moves in front of a fixed camera and a learned picture of the empty scene. Grayscale or colour, ~1–3 ms per frame. Reports *where* fruit are, not which (class `unknown`); still fruit are not found. See *Background detector* below |
| `motion:SPEC` | fixed camera: runs SPEC (e.g. `dnn:config/models/yolox_s_coco.yaml`) only on crops around what moved, and drops its detections on things that never move. Much faster when few fruit move; still fruit are not found. See *Motion gate* below |
| `blobs:SPEC` | fixed camera, for grayscale or blurred frames: every moving blob from the background detector, named by SPEC where it is sure (`unknown` otherwise). Tracks as well as `background`, plus names. See *Blobs with names* below |
| `tiled:SPEC` | small fruit (blueberries, fruit far from the camera): SPEC on overlapping full-resolution tiles of the frame plus one full-frame pass, merged. `--tile_zoom=2` enlarges the tiles for even smaller fruit. Costs several full-frame passes. See *Small fruit* below |
| `oracle` | synthetic sources only: the exact ground truth as detections, optionally degraded with `--oracle_noise=PX`, `--oracle_miss=RATE`, `--oracle_fp=PER_FRAME`. Like a real detector it does not see fruit hidden behind others, and reports only the visible part of partly hidden ones. Tests the tracker independently of detector quality. |

The YOLOX models are not in git. Download them (Apache-2.0, checksums verified) with:

```powershell
cmake -P tools/download_models.cmake
```

Our own trained models (`fruit_colour_tiny.onnx`, `fruit_yolox_tiny.onnx`, ...) are not
downloadable from anywhere public. They move between computers as files attached to
`models-*` releases of this repo, with checksums. You need the GitHub CLI, installed and
logged in once per computer (`winget install GitHub.cli`, then `gh auth login`):

```powershell
.\tools\models.ps1 push    # upload models\*.onnx (except the YOLOX downloads) as a new release
.\tools\models.ps1 pull    # download the newest models release into models\
.\tools\models.ps1 list    # show the models releases
```

`pull -Tag models-YYYYMMDD-HHMM` gets an older release. `pull` keeps a local model that
differs from the release unless you add `-Force`. `push -Files data\oi_gray_run\fruit_gray_tiny.onnx`
uploads other files, and `push -Notes "..."` records what changed.

With a synthetic source, `--eval` prints per-class precision/recall against the ground
truth when the run ends, e.g.:

```powershell
.\build\msvc-release\fruitfinder.exe --source=synthetic:config/scenes/fruit_mix.yaml --detector=classical --eval --headless --speed=0 --frames=300
```

### Background detector (`--detector=background`)

A colour-free detector for the OptiTrack set-up: a fixed camera looking at a plain
background. It learns what the empty scene looks like (the per-pixel median of frames
spread over the first second, so fruit already flying through do not end up in it), then
reports blobs that differ from it by more than the measured sensor noise. The background
keeps adapting to slow lighting changes; a whole-frame change (lights switched, camera
bumped) starts the learning again. It works at up to 640 px wide internally, so it costs
about the same at any camera resolution.

```sh
./build/macos-brew/fruitfinder --source=synthetic:config/scenes/highspeed_mono.yaml --preload=500 --detector=background --async --eval --headless
./build/macos-brew/fruitfinder --source=webcam --detector=background --track --async --mono
```

Measured on the synthetic scenes in grayscale (`--mono`, 600 frames, sync, with `--track`):

| Scene | `background` recall / precision | YOLOX-S recall | MOTA |
|---|---|---|---|
| tracking_crossing (30 fps) | 0.79 / 0.91 | 0.12 | 0.68 |
| tracking_thrown_240 (240 fps) | 0.90 / 0.78 | — | 0.65 |
| highspeed_mono (500 fps) | 0.80 / 0.70 | — | 0.45 |
| tracking_occlusion (30 fps) | 0.79 / 0.67 | — | 0.39 |

At 500 fps in `--async` mode it runs at ~420 Hz beside the tracker (YOLOX-Nano: 30 Hz,
and no fruit found in grayscale). Limits, by design:

- **Only moving things.** A fruit lying still from the start is part of the background,
  and one that stops fades into it over ~10 s. Hands, people and shadows that move are
  found too, so keep the view clear apart from the fruit.
- **No class.** Detections are `unknown`; `--only` therefore filters them all out. (A
  banana-from-shape guess exists in the code, `guess_banana`, but is off: half-hidden round
  fruit leave banana-shaped crescents.) Pair it with a classifier for the class.
- **Touching fruit merge** into one blob, so the tracker sees one box where two fruit
  overlap; most false positives in the table are such merged or split blobs.
- **Start-up.** Until the first three warm-up frames are in (~0.25 s), fruit already in
  view leave "ghost" detections where they started.

### Motion gate (`--detector=motion:SPEC`, `run.cmd -Motion`)

For a fixed camera, wrap any detector (usually a YOLOX model) so it only looks where
something moved, and only reports what moved:

```powershell
tools\run.cmd -Webcam -Motion                                                    # default model, gated
.\build\vs\RelWithDebInfo\fruitfinder.exe --source=synthetic:config/scenes/static_clutter.yaml --detector=motion:dnn:config/models/yolox_s_coco.yaml --track --eval
```

- **Crops.** The background detector (above) finds the moving blobs. Each gets a window
  about three times its size (at least 96 px; with less context the model missed more
  fruit), and the model runs on each window instead of on the whole frame. Windows run at
  the scale a full-frame pass would use, but small ones keep up to their own resolution (up
  to 128 network px), which helps small or distant fruit. The network size is one of a few
  fixed squares (128, 192, 256, 384 px or the model's own): YOLOX runs at any of them and
  its time follows the area (YOLOX-S: a 128 px window costs ≈ 6 % of a 640 px pass, 384 px
  ≈ 35 %), but OpenCV re-plans the network whenever the input shape changes, which costs more
  than a small inference, so each size keeps its own loaded copy of the model. When the
  windows together would cost more than 60 % of a full pass (many fruit, or big ones), one
  full-frame pass runs instead. When nothing moves, the model does not run at all.
- **Filter.** A detection is kept only when at least 15 % of its box moved, so fruit
  pictures, look-alikes and anything else that never moves drop out, even in a full-frame pass.
- **Start-up and re-learning.** On the first frame, and after a lighting change or a camera
  bump, frames go to the model whole and unfiltered until a background exists again.
- **Limits.** The same as the background detector: fruit lying still from the start are
  never seen, and a fruit that stops fades out after ~10 s (the tracker coasts over shorter
  stops). Touching fruit share a window, which is fine: the model separates them.
- **With `--mono_detector`** the switch goes inside the gate (one background model,
  re-learned when Mono is toggled, since the picture changes).

The viewer's details panel (**v**) and the headless progress lines show what the gate did
(`4 moving, 3 crops (21%), 1 static dropped`: the percentage is the network work compared
with a full-frame pass), and the end of a run prints a summary (share of frames cropped,
full or idle, and the average network work per frame). `config/scenes/static_clutter.yaml` is
`tracking_crossing` plus four still fruit look-alikes that are not in the ground truth,
so every detection on them counts as a false positive.

Measured with YOLOX-S in colour (150 frames, 240 for thrown; sync, `--track --eval`; the PC
was also training, so times are rough):

| Scene | plain: precision / recall / MOTA | `motion:`: precision / recall / MOTA | gate |
|---|---|---|---|
| static_clutter (still look-alikes) | 0.73 / 0.61 / 0.39 (196 FP) | **0.90** / 0.61 / **0.59** (57 FP) | 287 static detections dropped |
| tracking_thrown_240 (5 thrown fruit, 1280 px) | 1.00 / 0.27 / 0.26, ≈ 830 ms/frame | 1.00 / 0.28 / 0.28, **≈ 230 ms/frame** | 95 % of frames as crops |
| tracking_crossing (6 fruit, 960 px) | 0.90 / 0.55 / 0.55 | 0.90 / 0.55 / 0.51 | 93 % full frame |
| tracking_crowd (20 fruit) | 0.67 / 0.07 / 0.09 | same | 100 % full frame |

So the filter removes clutter wherever it is, and the crops pay off when a few fruit move
in a large frame (the OptiTrack case). With many fair-sized fruit at once the windows would
cost more than one full pass, so the gate runs full frames, which is no slower than plain.

### Blobs with names (`--detector=blobs:SPEC`)

`motion:` keeps only what the model finds. In grayscale or blurred frames the model finds
little (the grey-trained model sees 3–34 % of the fruit in the grey test scenes), while the
background detector finds most of them but cannot name them. `blobs:` keeps every moving
blob, with the background detector's box, and names it from the model when the model is
sure:

```powershell
.\build\vs\RelWithDebInfo\fruitfinder.exe --source=synthetic:config/scenes/highspeed_mono.yaml --detector=blobs:dnn:config/models/fruit_yolox_tiny.yaml --track --eval --headless --speed=0
```

- The model runs where things move, as in `motion:` (same crops). Its boxes that overlap
  are merged first: it often puts two boxes with different names on one fruit.
- A blob takes the name of the one detection on it that scores at least 0.6; a wrong name
  costs the tracker more than no name (the tracker will not give a "pear" detection to an
  "apple" track), so unsure detections only leave the blob unnamed. A blob with two or more
  such detections (touching fruit seen as one blob) is replaced by them. A blob with none
  is reported as `unknown`. The tracker's class vote then names a track from the frames
  where the model was sure.
- `--eval` shows the effect: the detection table's *found but not named* line counts hits
  without a class, and the tracking report's *class of matched tracks* line says how often
  a tracked fruit carried the right name, a wrong one, or none.

Grayscale scenes, 300 frames, sync, grey-trained YOLOX-Tiny (`fruit_yolox_tiny`):

| Scene | model alone: recall / MOTA | `background`: recall / MOTA | `blobs:` recall / MOTA | `blobs:` tracks named right / wrong |
|---|---|---|---|---|
| tracking_crossing (`--mono`) | 0.34 / 0.43 | 0.69 / 0.50 | 0.69 / 0.50 | 78 % / 18 % |
| tracking_occlusion (`--mono`) | 0.15 / 0.14 | 0.79 / 0.09 | 0.79 / 0.09 | 13 % / 0 % |
| tracking_crowd (`--mono`, 20 fruit) | 0.03 / 0.02 | 0.82 / 0.58 | 0.82 / 0.58 | 5 % / 0 % |
| highspeed_mono (500 fps) | 0.20 / 0.23 | 0.83 / 0.36 | 0.83 / 0.36 | 18 % / 0 % |

So `blobs:` tracks exactly as well as the background detector and adds names where the
model can give them; how many depends on the model, and the grey model barely knows these
drawn grey fruit (real footage and a better grey model will raise it). In colour, where
the model is good, use `motion:` instead: background blobs are looser boxes (shadows
included), and on colour `tracking_crossing` `motion:` scores MOTA 0.51 against 0.27.

### Small fruit (`--detector=tiled:SPEC`)

A network with a fixed input shrinks the whole frame into it: a 1280-px frame into
YOLOX's 640 px halves every fruit, and a 7-px blueberry becomes 3.5 px, too small to find.
`tiled:` runs SPEC on overlapping tiles of the frame at full resolution instead, plus one
full-frame pass for fruit too big for the tiles, and merges the results:

- **Tiles** are the network's input size in frame pixels (`--tile_zoom=Z` makes them Z
  times smaller and enlarges them Z times into the network), spread evenly with at least
  a quarter of a tile shared between neighbours, so a fruit up to about that size is whole
  in some tile.
- **Cut fruit:** a tile's detection that touches one of its inner edges (not the frame's) is
  a piece of a fruit that is whole in a neighbouring tile or in the full-frame pass, so it
  is dropped; so is a box near an inner edge that lies inside a bigger box of the same
  class from the full-frame pass (the model's box of a cut piece often stops short of the
  cut). Duplicates across tiles are merged, and one fruit keeps one class.
- **Cost** is about (tiled area × zoom²) / network area passes, plus the full-frame one:
  7 passes for 1280×1024 at YOLOX's 640 px, 21 at `--tile_zoom=2`. `--tile_roi=x,y,w,h`
  tiles only the part of the frame where small fruit can be (the table, the conveyor); the
  full-frame pass still sees everything. A frame that fits in one tile gets one plain pass.

Measured on [small_fruit](config/scenes/small_fruit.yaml) (1280×1024, eight fruit of
24–64 px, one medium and two big ones; YOLOX-S COCO, 40–60 frames, macOS dev Mac):

| Detector | Recall | Precision | MOTA (`--track`) | ms / frame |
|---|---|---|---|---|
| `dnn:` (full frame) | 0.21 | 1.00 | 0.20 | ~140 |
| `tiled:dnn:` | 0.38–0.40 | 1.00 | — | ~930 |
| `tiled:dnn:` `--tile_zoom=1.5` | 0.73 | 0.99 | — | ~1,800 |
| `tiled:dnn:` `--tile_zoom=2` | 0.95 | 1.00 | 0.92 | ~2,700 |
| `tiled:dnn:` `--tile_zoom=2 --tile_roi=0,512,1280,512` (lower half only) | 0.54 | 1.00 | — | ~1,500 |

The drawn 25-px fruit are below what the COCO model recognises at 1:1, so zoom is what
finds them; on real footage the right zoom depends on the fruit's size in pixels and the
model (a model trained with small fruit needs less). Big fruit are unaffected: on
`fruit_table` tiled and full-frame score the same. YOLOX-Nano tiled at zoom 2 finds about as
many fruit but calls many small oranges apples (recall 0.72 counting the class), at ~1,800
ms. With `--async`, the tracker's per-frame template refinement should cover the frames
between the slow passes (not measured on this scene yet). Tiling works with any SPEC
(`tiled:classical`, inside `motion:`, and as `--mono_detector=tiled:...`).

`--build_info` prints how OpenCV was built (threads, SIMD), useful when checking speed.

All third-party components must be permissively licensed; see [THIRD_PARTY.md](THIRD_PARTY.md).

### Training data (`fruitfinder_dataset`)

Generates domain-randomised synthetic training images for all 10 fruit classes in COCO
2017 layout (what YOLOX trains on): random fruit, sizes, rotations, colours, lighting,
cluttered backgrounds, blur and noise; by default half the images are grayscale.

```powershell
.\build\msvc-release\fruitfinder_dataset.exe --out=data/fruit_synth --count=20000 --preview=20
```

`--preview=N` saves the first N images with their boxes drawn, to check labels by eye.
About 30 images/s on the dev PC.

`--footage=SOURCE --truth=LABELS` instead turns hand-labelled real footage (a recording,
video or image folder, with the same labels `--truth` scores) into the same COCO layout:
the way real grayscale frames from the OptiTrack cameras get into the training set.

```powershell
.\build\msvc-release\fruitfinder_dataset.exe --footage=replay:recordings/ot1 --truth=labels/ot1 --out=data/footage/ot1 --every=4 --val=0.2
```

Setting up the training environment, a one-minute check
of the whole chain (`training/smoke_test.py`), merging with real photos, training and ONNX
export are described in [training/README.md](training/README.md).

### Tracking (`--track`)

`--track` follows detections over time: a Kalman filter per fruit (constant velocity,
with manoeuvre detection for bounces and catches), Hungarian assignment with IoU and
distance gating, and class voting. In the app, `--min_conf` is the one confidence gate:
every detection at or above it may start or extend a track (the tracker's ByteTrack-style
high/low score bands are still there for library use and the benchmarks). With the oracle
detector's false positives (scores 0.2–0.6), 0.5 scores better than 0.3; with real fruit
in dim light YOLOX-S can stay around 0.2–0.4, so pick the cutoff for the scene.
All timing settings are in seconds, so the tracker behaves the same at 30 and 500 fps.
The viewer shows track ids, confidence and trails (see *Track output* below for
files and streaming). With `--eval` (a synthetic source, or labelled footage with
`--truth`, below) it also prints MOTA, IDF1, ID switches and centre error.

Fruit that disappear for a while (behind another fruit, a hand, or out of the detector's
view) keep their id: a lost track is no longer reported but is kept for 3 s, and a new
detection takes it back if it is the same class and within a distance that grows with
the time it was gone. A fruit partly hidden behind another detected object keeps its
full size and true centre instead of shrinking to its visible part. Once the detector
has been consistent about a fruit's class, detections of another class are never
assigned to it, so two fruit passing behind the same occluder do not swap ids.

The tracker also compares how fruit look (`--appearance`, on by default): a small colour
histogram of each fruit (brightness only on grayscale frames) is added to the matching
cost, and once a track has seen its fruit cleanly a few times it never takes a detection
that looks clearly different. That keeps a red and a green apple apart when they cross,
when one of them is missed for a frame, or when one reappears. In `--async` mode on
colour frames it also rejects per-frame template matches that slid onto a different-
coloured fruit. It costs ~10 µs per detection (colour) or ~1.5 µs (grayscale), plus
~10 µs per track per frame in `--async` mode on colour frames; `--appearance=0` (or
`appearance: 0` in the config file) turns it off. Fruit that really change colour from
one side to the other may lose their id when they turn; turn it off if that happens.

```powershell
.\build\msvc-release\fruitfinder.exe --source=synthetic:config/scenes/tracking_crossing.yaml --detector=classical --track
.\build\msvc-release\fruitfinder.exe --source=synthetic:config/scenes/highspeed_mono.yaml --detector=oracle --oracle_noise=1 --track --eval --headless --speed=0 --frames=1000
```

### Scoring real footage (`--truth`)

Synthetic scenes have exact ground truth, but they are not real fruit. To score detection
and tracking on footage from the real camera, label a recording by hand and pass the
labels with `--truth`; `--eval` then works on any source, in sync and `--async` mode:

1. **Record** a clip of the real scene: crossings, occlusions, throws, whatever matters.
   `tools\run.cmd -Webcam --record=recordings/clip1` (or the **r** key in the viewer).
2. **Export the frames as images** for the labelling tool (PNG recordings already are):
   `fruitfinder --source=replay:recordings/clip1 --record=recordings/clip1_png --record_format=png --speed=0 --headless`
3. **Label in [CVAT](https://github.com/cvat-ai/cvat)** (MIT; self-hosted, or app.cvat.ai
   if the footage may leave your PC): create a task from `frames/*.png`, with labels named
   like Fruit-Finder's classes (`banana`, `apple`, …). Draw each fruit as a rectangle
   **track**: set boxes on a few keyframes and CVAT interpolates the frames between; fix
   the frames where it drifts. Tick *occluded* when a fruit is mostly hidden. Label
   every fruit in every frame of the stretch you care about.
4. **Export** the task as *MOT 1.1* and unzip it (a folder with `gt/gt.txt` and
   `gt/labels.txt`).
5. **Score**, replaying the recording:

```powershell
.\build\vs\RelWithDebInfo\fruitfinder.exe --source=replay:recordings/clip1 --truth=labels/clip1 --detector=dnn:config/models/fruit_colour_tiny.yaml --track --eval --headless --speed=0
```

Frames from the first to the last labelled one are scored (a frame there without boxes has
no fruit); frames outside are skipped, so labelling part of a clip is fine. Occluded boxes
are ignored (neither a hit nor a miss), like mostly-hidden fruit in synthetic scenes.
Detection is scored against the whole labelled box, tracking against the same. Labels
that are not fruit names (a hand, a person) are skipped. In the viewer, `--truth` boxes
are drawn like synthetic ground truth (**g** toggles them), which is a quick check that
labels and frames line up.

MOT frame numbers count frames in the order they were labelled, starting at 1; for a
recording they are matched to its frame ids through `frames.csv` (the PNG copy keeps the
original ids, so either recording works). For a video file (`video:`) or image folder,
frame *n* is the *n*-th frame. `--truth` also takes a CSV with a header and the columns
`frame, label, x, y, w, h` (optional `object_id`, `visible` 0–1), where `frame` is the
frame id: the format `--ground_truth` writes, so a synthetic scene's ground truth can be
replayed as labels.

### Track output (files and UDP)

Confirmed tracks leave the program every frame through any combination of:

| Option | Output |
|---|---|
| `--tracks_csv=FILE` | CSV, one row per track: `frame_id,t_ns,track_id,class,state,x,y,w,h,vx,vy,confidence` |
| `--tracks_json=FILE` | JSON Lines, one object per frame |
| `--udp=HOST:PORT` | UDP stream to another program (unicast, broadcast or multicast address; `[::1]:PORT` for IPv6) |
| `--udp_format=binary\|json` | `binary` (default): compact little-endian packets; `json`: the same objects as `--tracks_json` |

Boxes are in pixels (top-left origin), velocities in px/s, `t_ns` is the frame
timestamp from the source. A JSON object looks like:

```json
{"frame":12,"t_ns":400000000,"width":1280,"height":1024,"tracks":[{"id":3,"class":"apple",
 "state":"confirmed","x":100.25,"y":40.50,"w":30.00,"h":31.00,"vx":120.40,"vy":-3.10,"confidence":0.912}]}
```

The binary format (32-byte header plus 36 bytes per track, at most 1400 bytes per
datagram, split over several when there are many tracks, with a sequence number for
loss detection) is specified in
[include/fruitfinder/output/track_output.hpp](include/fruitfinder/output/track_output.hpp).
Every frame is sent, even with no tracks, so receivers also get a heartbeat. Two
receivers are included, to check a stream or as a starting point for your own:

```powershell
.\build\msvc-release\fruitfinder_listen.exe --port=9870          # C++; --quiet for statistics only
python tools/receive_tracks.py --port 9870                      # Python, standard library only
.\build\msvc-release\fruitfinder.exe --source=synthetic:config/scenes/fruit_mix.yaml --detector=classical --track --udp=127.0.0.1:9870
```

Measured: 500 fps with 5 tracks to a local receiver, 0 datagrams lost and no
measurable change in pipeline latency.

### OptiTrack cameras

Live capture from an OptiTrack camera uses the OptiTrack **Camera SDK** (Windows only,
proprietary; check its license terms before distributing). Build with:

```powershell
cmake --preset msvc-release -DFRUIT_WITH_OPTITRACK=ON -DOPTITRACK_CAMERASDK_DIR="C:/Program Files/OptiTrack/CameraSDK"
cmake --build --preset msvc-release
.\build\msvc-release\fruitfinder.exe --source=optitrack --camera_fps=240 --detector=classical --async --record=recordings/ot1
```

Options: `--camera_fps`, `--optitrack_exposure`, `--optitrack_ir` (LED ring 0–15),
`--optitrack_ir_filter` (IR-pass filter; default visible light on filter-switch models),
`--optitrack_mjpeg`. Close Motive first: only one program can own the cameras.

**Status: not yet tested.** The source (`src/sources/optitrack/optitrack_source.cpp`) is
written against the Camera SDK's documented API but has never been compiled against a
real SDK or run with a camera; small changes for the installed SDK version are likely.
Without the SDK, `--source=optitrack` explains how to enable it. On Linux/macOS, record
on Windows and replay the recording, or stream live frames (next section).

### Streaming frames between machines (`--serve`, `net:`)

The Camera SDK only runs on Windows. To process live OptiTrack frames on Linux or
macOS (or on a second Windows PC), the capture PC serves its frames over TCP and the
processing machine connects to it:

```powershell
# capture PC (Windows, cameras attached): no processing, just serve
.\build\msvc-release\fruitfinder.exe --source=optitrack --camera_fps=240 --serve=9871 --headless
# processing machine (any OS)
./build/linux-release/fruitfinder --source=net:capture-pc:9871 --detector=classical --async
```

`--serve` works with any source and in both normal and `--async` mode, and can be
combined with processing and `--record` on the capture PC. It serves one client at a
time (a new connection replaces the old one). When the link or the client can't keep
up, the server drops frames instead of slowing capture down; the receiver counts gaps
in frame ids. Frame ids and timestamps are the capture PC's.

Frames are sent raw, so plan the link for width × height × channels × fps: 1280×1024
grayscale at 240 fps is ~315 MB/s, which needs 10 GbE (gigabit carries ~115 MB/s; at
gigabit, use ≤ ~90 fps at that size, or a smaller camera window). The protocol is
documented in [frame_stream.hpp](include/fruitfinder/io/frame_stream.hpp).

Measured on the dev PC (both ends on one machine, loopback): 1280×720 colour at 240 fps
(660 MB/s) received with the async pipeline and classical detector: 0 frames dropped by
the client, latency p50 0.7 ms; raw transport peaks at ~590 fps of that size (1.6 GB/s).

### High-rate pipeline (`--async`)

`--async` runs three threads: capture → tracking → detector. The tracking thread
handles **every** frame: it predicts each fruit and refines its position by grayscale
template matching (with drift correction). The detector runs on its own thread on the
newest frame, at whatever rate it manages. Its late results are matched against where
each track was *at the detection frame's time*. New tracks are "caught up" through the
recent frames, so they start at the fruit's current position. With a slow detector (period
or result delay of 0.1 s or more), a new track is reported as soon as one detection with a
score of at least 0.7 arrives, rather than after a second detection a whole period later.
Capture never waits on tracking (live sources drop frames if tracking falls behind; files
are lossless). `tools\run.cmd` uses this mode for live sources by default.

Measured on the dev PC's webcam (dim room, a banana YOLOX-S scores at about 0.2, cutoff
0.15): async tracked it in 512 of 600 frames at 28 fps with the detector at 2.4 Hz; the same
scene replayed through both modes gave 246/300 frames async and 186/300 synchronous.
YOLOX-Nano is 7x faster (48 ms) but did not see that banana (scores below 0.1) and reported
a false orange, so YOLOX-S is the default. `models\fruit_colour_tiny.onnx` (`-Detector
fruit-colour`) scored a banana at 0.7 on the same webcam (view at 31 fps, detector at about
5 Hz), but missed a backlit green banana that YOLOX-S scored at 0.82, so it is no longer the
default.

```powershell
# 500 fps grayscale, a 35 ms detector emulated by the oracle, real time
.\build\msvc-release\fruitfinder.exe --source=synthetic:config/scenes/highspeed_mono.yaml --preload=500 --detector=oracle --oracle_latency=35 --async --eval
# 240 fps colour with the classical detector
.\build\msvc-release\fruitfinder.exe --source=synthetic:config/scenes/tracking_thrown_240.yaml --preload=480 --detector=classical --async
```

| Option | Meaning |
|---|---|
| `--async` | threaded pipeline (needs a detector) |
| `--appearance=0\|1` | tracker colour cue, on by default (see *Tracking*) |
| `--detect_hz=N` | cap the detector rate |
| `--preload=N` | read N frames into memory first, so the renderer/disk is not what's measured |
| `--oracle_latency=MS` | make the oracle detector take this long (emulates a real network) |

At the end it prints frame/detector latency percentiles, rates, drops and the template
match success rate. In the viewer, only q / o / g / h work in async mode.

Micro-benchmarks and a deterministic latency simulation:

```powershell
.\build\msvc-release\fruitfinder_bench.exe                     # refine, Kalman, assignment, ring
.\build\msvc-release\fruitfinder_bench.exe highrate config/scenes/highspeed_mono.yaml 500 17 17
#   args: scene, frames, detector latency (frames), detector period (frames), [scale], [trace object id],
#         [appearance 0/1], [single-detection confirm score, 0 = off], [false boxes per detection]
```

### Other options

| Option | Meaning |
|---|---|
| `--config=FILE` | Load defaults from a YAML file (see [config/default.yaml](config/default.yaml)); command-line options override it |
| `--speed=X` | Playback speed for file sources (`0` = as fast as possible) |
| `--loop` | Restart file sources at the end |
| `--mono` | Start with mono on: detect and track on 8-bit grayscale, like an OptiTrack camera (works with `--async` too). Viewer: **Mono** slider or **m** key |
| `--mono_detector=SPEC` | Detector for grayscale frames (same values as `--detector`), e.g. a grayscale-trained `dnn:config/models/fruit_yolox_tiny.yaml`; colour frames keep `--detector` |
| `--tile_zoom=Z` | `tiled:SPEC`: network pixels per frame pixel in the tiles (default 1; 2 finds smaller fruit at 4× the cost) |
| `--tile_roi=x,y,w,h` | `tiled:SPEC`: tile only this part of the frame, in pixels (default: all of it) |
| `--record=DIR` | Record every frame into `DIR` (works in `--async` mode too) |
| `--record_format=raw\|png` | `raw` (default): one `frames.bin`, fast enough for 500 fps; `png`: one image per frame, smaller but slow |
| `--record_dir=DIR` | Where the **r** key puts recordings (default `recordings/`) |
| `--ground_truth=FILE` | Synthetic sources: write per-frame ground truth CSV |
| `--truth=LABELS` | Hand labels for `--eval` on recorded footage: a CVAT *MOT 1.1* export (folder, or `gt.txt` with `labels.txt` beside it) or a ground-truth CSV (see *Scoring real footage*) |
| `--cutouts=DIR` | Synthetic sources: draw each fruit as a real photo cutout of its class from `DIR` (made by `training/make_cutouts.py`; see [training/README.md](training/README.md)) |
| `--frames=N` | Stop after N frames |
| `--headless` | No window; prints progress once a second |
| `--view=minimal\|full` | Viewer style at start (default `minimal`); the **v** key switches |
| `--roi` | Start with the zoom panel on: the primary fruit (the most confident one shown), cropped and enlarged in a square panel to the right of the video. The panel stays on that fruit while it is shown, then moves to the next most confident; the crop is smoothed over frames and shows the zoom factor. The **z** key toggles it |
| `--only=CLASS` | Detect and track one fruit class only, e.g. `--only=apple` (default: all). Viewer: **Fruit** slider or **c** key |
| `--max_fruit=N` | Track at most N fruit, the most confident ones (default `0` = unlimited, for an unknown number). Viewer: **Max fruit** slider (0–20) |
| `--min_conf=X` | Ignore detections below confidence X, 0–1 (default `0.3`). Everything at or above it may start and continue a track. Lower it when real fruit is missed (e.g. dim light), raise it when false tracks appear. Viewer: **Min conf %** slider |

| `--axis_points=N` | Bananas: N points (default 4; 2–8, 0 = off) along the fruit's centre line, tip to tip, plus their angle (`angle_deg`, first → last point). Drawn in the viewer (tip 1 larger) and written to `--tracks_csv` (`angle_deg,p1x,p1y,…`) and JSON (`"points":[[x,y],…]`); not in the binary UDP format. Found from the banana's pixels inside its box (yellow hue in colour, brightness threshold in grey); tip 1 stays on the same end from frame to frame |

These three filters apply before the tracker, so track output (`--tracks_csv`, `--udp`, …)
and `--eval` see only what passes. Each fruit's label in the viewer shows its confidence
(the detector's score, smoothed over time). DNN models keep raw outputs down to 0.05, so
the cutoff can go below the `score_threshold` in their config.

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
| **v** | switch view: *minimal* (default: confirmed fruit with box, centre, id and a short trail; one status line) / *full* (lost tracks too, velocity arrows, info panel) |
| **c** | next fruit to track: all → banana → apple → … → pear → all (same as the **Fruit** slider) |
| **m** | toggle mono: simulate a grayscale camera on a colour source (same as the **Mono** slider) |
| **o** | toggle the status line / info panel |
| **g** | toggle ground-truth boxes (synthetic sources) |
| **z** | toggle the zoom panel of the primary fruit, right of the video (same as `--roi`) |
| **h** | print key help |

Sliders at the top of the window (OpenCV windows have no dropdowns; the status line spells
out the current choice, e.g. `2 apple (max 3) | conf >= 30%`):

| Slider | Values |
|---|---|
| **Fruit** | 0 = all, 1 banana, 2 apple, 3 orange, 4 lemon, 5 grape, 6 blueberry, 7 strawberry, 8 pineapple, 9 watermelon, 10 pear |
| **Max fruit** | 0 = unlimited, 1–20 = track at most this many (the most confident) |
| **Min conf %** | confidence cutoff, 0–100 |
| **Mono** | 0 = colour as the source sends it, 1 = 8-bit grayscale (simulated OptiTrack-style camera). Not shown when the source is already grayscale |
| **Target fps** | Live sources in the `--async` viewer. 0 = every frame the camera sends; N = ask the camera for N fps and skip frames that arrive faster. Range 0–120, or up to twice the camera's rate for faster cameras. Starts at `--camera_fps` |

**Mono** converts every frame to 8-bit grayscale before detection, tracking, track output,
`--serve` and `--record`, so a webcam or colour clip behaves like a grayscale camera. It can
be switched while running (not while recording: a recording keeps one pixel format), and
fruit keep their track ids across the switch. Detectors behave as they would on a real
grayscale camera: `classical` needs colour and finds nothing, and the COCO YOLOX models
lose most of their accuracy (on `tracking_crossing`, YOLOX-S finds no oranges in grayscale,
fewer bananas and apples), which is what the grayscale-trained fruit model is for (see
[training/README.md](training/README.md)). The status line shows `MONO` while it is on.

`--mono_detector=SPEC` gives grayscale frames their own detector while colour frames keep
`--detector`, so the **m** key switches models along with the pixels. `tools\run.cmd` adds
`--mono_detector=dnn:config/models/fruit_yolox_tiny.yaml` by itself when
`models\fruit_yolox_tiny.onnx` exists and the detector is a colour-only model (YOLOX-S,
Nano or `fruit-colour`);
pass `--mono_detector=none` to turn that off, or `-Detector fruit` to use the fruit model
for colour too. That model is trained with half of its images turned grey (see
[training/README.md](training/README.md)); it is also faster (416 px input, ≈ 60–80 ms per
frame on the CPU against ≈ 300 ms for YOLOX-S), so the tracker gets corrected more often.

**Target fps** asks the camera for the new rate (OpenCV webcams, OptiTrack cameras), but
many webcams ignore the request or only offer a few fixed rates, so it reliably lowers the
rate but can raise it only as far as the camera allows. The status line shows what
actually happens, e.g. `15 fps (target 15, camera 30)`: frames tracked per second, the
target, and what the camera delivers. The **v** info panel also counts the skipped frames.

### Synthetic scenes

Scenes are YAML files describing fruit shapes (ellipse, banana, cluster), colours and
motions (linear with wall bounces, circle, ballistic with gravity). Motion is analytic, so
ground truth is exact and identical at any simulated frame rate. Ground truth includes
how much of each fruit is visible (objects listed later are drawn in front); `--eval`
ignores fruit that are mostly hidden, scores detections against the visible part and
tracks against the whole fruit. Examples:
Fruit are rendered with 3-D shading, fruit-specific surface texture (peel, stripes,
seeds, pineapple diamonds, banana ridges and tips), stems, soft shadows and an optional
textured background (`shaded: 0` gives the old flat look).

| Scene | What it tests |
|---|---|
| [fruit_mix](config/scenes/fruit_mix.yaml) | nine fruit types, 30 fps, colour |
| [fruit_table](config/scenes/fruit_table.yaml) | large realistic fruit on a textured table (for the COCO detector) |
| [tracking_crossing](config/scenes/tracking_crossing.yaml) | same-class fruit crossing paths |
| [tracking_occlusion](config/scenes/tracking_occlusion.yaml) | fruit passing behind a watermelon |
| [tracking_crowd](config/scenes/tracking_crowd.yaml) | 20 fruit at 60 fps |
| [tracking_lookalike](config/scenes/tracking_lookalike.yaml) | same-class fruit in different colours crossing (use `--detector=oracle`) |
| [tracking_thrown_240](config/scenes/tracking_thrown_240.yaml) | juggled fruit at 240 fps with motion blur |
| [highspeed_mono](config/scenes/highspeed_mono.yaml) | thrown fruit, 1280×1024 grayscale at 500 fps (OptiTrack-like) |
| [small_fruit](config/scenes/small_fruit.yaml) | 20–60 px fruit (and two big ones) at 1280×1024, for `tiled:` (COCO classes only) |

Any scene can show real fruit instead of drawn ones: `--cutouts=data/cutouts` replaces
each fruit with a photo cutout of its class (a scene file can also say `cutouts: DIR`).
Make the cutouts first with `training/make_cutouts.py` ([training/README.md](training/README.md)).

To render every scene into a replayable recording plus `ground_truth.csv` under
`data/synthetic/` (git-ignored; ~2 GB for the default 300 frames per scene):

```powershell
cmake -P tools/make_synthetic_data.cmake
```

Options: `-DFRAMES=N` (0 = full length), `-DSCENES="a;b"`, `-DAPP=path`, `-DOUT=folder`.

### Recording format

```
rec_YYYYMMDD_HHMMSS/
  recording.yaml   size, pixel format, nominal fps, source, image format, frame count
  frames.csv       index,frame_id,camera,t_ns,file
  frames.bin       raw: all frames back to back (width x height x channels bytes each)
  frames/00000000.png …   png: one lossless image per frame
```

Frames are written on a background thread, so recording does not slow capture down. If
the writer cannot keep up, frames are dropped and the count is reported. Measured on the
dev PC at 1280×1024 grayscale: raw keeps up with 500 fps (and replays at ~690 fps); PNG
manages ~30 fps. Recordings replay identically on any OS. An interrupted raw recording
keeps every fully written frame. To turn a raw recording into PNGs:
`fruitfinder --source=replay:DIR --record=OUT --record_format=png --speed=0 --headless`.

## Layout

```
include/fruitfinder/   public headers (core, sources, io, viz)
src/core/              frame type, clock, FPS counter, pacer, logging
src/sources/           webcam, video, image folder, replay, synthetic, OptiTrack, network sources
src/io/                recorder, frame stream server (TCP)
src/detection/         fruit classes, classical + DNN + oracle detectors, evaluation
src/tracking/          Kalman filter, Hungarian assignment, template refinement, tracker, metrics
src/pipeline/          threaded capture / tracking / detector pipeline
src/platform/          per-OS thread priority and naming, UDP and TCP sockets
src/output/            track output: CSV, JSON Lines, UDP (binary wire format)
bench/                 micro-benchmarks and the high-rate tracking simulation
src/tools/             fruitfinder_dataset (synthetic training data), fruitfinder_listen (track stream receiver)
training/              YOLOX training recipe, COCO merge script
src/viz/               viewer window and overlays
src/app/               the fruitfinder executable and its config
config/                app config, fruit catalog, model configs, synthetic scenes
models/                downloaded ONNX models (not in git)
tools/                 helper scripts (model download and sharing, synthetic data, Python track receiver)
data/                  generated synthetic datasets (not in git)
tests/                 GoogleTest unit tests
```
