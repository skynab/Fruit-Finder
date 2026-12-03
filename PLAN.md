# Fruit-Finder — Implementation Plan

A C++ program that detects and tracks fruit (banana, apple, grape, blueberry, pineapple,
watermelon, orange, lemon, strawberry, …) in video. It is built and tested on regular
OpenCV video sources first, and designed from day one so the frame source can be replaced
by OptiTrack's Camera SDK for high-frame-rate (240–1000+ fps) tracking.

**Platforms:** Windows, Linux and macOS are all first-class targets. The whole pipeline
(sources, detection, tracking, viewer, recording/replay, outputs) builds and runs on all
three. The one exception is live OptiTrack capture: the Camera SDK is Windows-only, so on
Linux/macOS OptiTrack data arrives through recordings or over the network (see Phase 6).

---

## 1. Guiding principles

1. **Source-agnostic core.** Detection and tracking never know where frames come from.
   Webcam, video file, recorded OptiTrack capture, and live OptiTrack cameras all go through
   one `IFrameSource` interface.
2. **Time is in seconds, never frames.** Every tracker parameter (track timeout, velocity
   noise, coasting limit) uses real timestamps. This lets the same tracker run correctly
   at 30 fps from a webcam and at 500 fps from a Prime camera, and copes with dropped frames.
3. **Split the slow detector from the fast tracker.** A neural-net detector cannot run at
   500 fps. The design (fully built in Phase 5) is:
   - **Detector** runs asynchronously at whatever rate it can manage (10–60 Hz). It finds
     fruit and their class.
   - **Fast tracker** runs on *every* frame. It uses cheap local updates (small ROI search,
     Kalman prediction) to keep positions current between detections.
4. **Grayscale is a first-class input.** Most OptiTrack cameras are monochrome and sense
   near-infrared (NIR) light. Color cues that work on a webcam (yellow = banana) are gone
   there. Every detector must have a grayscale path, and the color-based detector is only a
   development stand-in.
5. **Record everything, replay deterministically.** Any live capture can be saved with its
   hardware timestamps and replayed through the exact same pipeline. That is how we debug
   high-speed problems without the cameras attached.
6. **Measure before optimizing.** Benchmarks and tracking metrics exist before the
   high-speed work starts.
7. **Portable by default, platform code at the edges.** Core code uses only standard C++20
   and OpenCV. Anything OS-specific (camera SDKs, thread priority, GPU runtimes) sits behind
   an interface in `src/platform/` or `src/sources/`, compiled per OS. CI builds and tests
   all three OSes on every push, so portability breaks are caught right away.

---

## 2. Target architecture

```
                 ┌────────────────────────────────────────────────────────────┐
                 │                       IFrameSource                         │
                 │  OpenCvCaptureSource │ ImageSequenceSource │ ReplaySource  │
                 │  SyntheticSource     │ OptiTrackSource (Camera SDK, Win)   │
                 │  NetworkSource (frames streamed from a Windows capture PC) │
                 └──────────────┬─────────────────────────────────────────────┘
                                │ Frame {id, t_ns, cam, img (pooled), format}
                                ▼
                     SPSC ring buffer (per camera, fixed size, no allocation)
                                │
          ┌─────────────────────┼──────────────────────────────┐
          │ every frame         │ latest frame only            │ decimated (~60 Hz)
          ▼                     ▼ (drop old frames)            ▼
 ┌─────────────────┐   ┌──────────────────┐           ┌─────────────────┐
 │  FastTracker    │◄──│  IDetector       │           │ Viewer/overlay  │
 │  KF predict +   │   │  (async thread)  │           └─────────────────┘
 │  ROI refine +   │   │  Classical / DNN │
 │  association    │   └──────────────────┘
 └────────┬────────┘     detections timestamped with *capture* time
          │ Track {id, class, pos, vel, box, confidence, state}
          ▼
 ┌─────────────────────────────────────────────┐
 │ Outputs: CSV/JSON log, UDP stream, recorder │
 └─────────────────────────────────────────────┘
          │ (Phase 7, optional)
          ▼
   Multi-camera triangulation → 3D tracks
```

### Threads
| Thread | Work | Rate |
|---|---|---|
| Capture (one per camera) | Pull frames from SDK/OpenCV, stamp, push to ring | Camera rate |
| Fast tracker | Predict, ROI refine, merge detections, publish tracks | Camera rate |
| Detector | Run detector on newest available frame | As fast as it can |
| Viewer | Draw overlays, handle keys | ~60 Hz |
| Output/recorder | Write logs, stream, save raw frames | Camera rate (buffered I/O) |

In Phases 1–4 all of this runs on one thread in order (simple to debug). Phase 5 splits
it apart.

---

## 3. Core data types (first draft)

```cpp
enum class PixelFormat { Mono8, BGR8 };

struct Frame {
    uint64_t    id;          // monotonically increasing per camera
    int64_t     t_ns;        // capture timestamp (hardware timestamp when available)
    int         camera;      // camera index
    PixelFormat format;
    cv::Mat     image;       // wraps a pooled buffer; no per-frame heap allocation
};

enum class FruitClass : uint8_t {
    Banana, Apple, Orange, Lemon, Grape, Blueberry, Strawberry,
    Pineapple, Watermelon, Pear, Unknown
};

struct Detection {
    cv::Rect2f  box;         // pixels
    FruitClass  cls;
    float       score;       // 0..1
    int64_t     t_ns;        // timestamp of the frame it came from
    int         camera;
};

enum class TrackState { Tentative, Confirmed, Lost };

struct Track {
    uint32_t    id;
    FruitClass  cls;          // majority vote over recent detections
    TrackState  state;
    cv::Point2f pos;          // box center, px
    cv::Point2f vel;          // px/s
    cv::Size2f  size;         // px
    float       confidence;
    int64_t     last_detected_ns;
    int64_t     last_updated_ns;
};

class IFrameSource {
public:
    virtual ~IFrameSource() = default;
    virtual bool open() = 0;
    virtual bool read(Frame& out) = 0;     // blocking; false at end of stream / error
    virtual double nominalFps() const = 0;
    virtual cv::Size resolution() const = 0;
    virtual PixelFormat format() const = 0;
    virtual void close() = 0;
};

class IDetector {
public:
    virtual ~IDetector() = default;
    virtual std::vector<Detection> detect(const Frame& f) = 0;
    virtual bool supports(PixelFormat fmt) const = 0;
};
```

### Fruit catalog (config, not code)
A YAML file (read with `cv::FileStorage`, so no extra dependency) describes each class:
physical size range in mm, shape prior (sphere / elongated / cluster), HSV ranges for the
classical detector, and whether it is usually seen as a cluster (grapes, blueberries). This
size prior also helps reject false detections once we know the camera's scale.

---

## 4. Repository layout

```
Fruit-Finder/
├── CMakeLists.txt
├── CMakePresets.json            # msvc-*, linux-*, macos-* (debug/release)
├── vcpkg.json                   # opencv4 (per-OS features), gtest, optional onnxruntime
├── .github/workflows/ci.yml     # build + test on windows / ubuntu / macos
├── config/
│   ├── default.yaml             # pipeline settings
│   └── fruit_catalog.yaml
├── include/fruitfinder/         # public headers (types, interfaces)
├── src/
│   ├── core/                    # Frame, buffer pool, ring buffer, clock, config
│   ├── platform/                # thread priority/affinity, high-res sleep (win/linux/mac)
│   ├── sources/                 # OpenCV, image-seq, replay, synthetic, network, optitrack/ (Win)
│   ├── detection/               # classical/, dnn/
│   ├── tracking/                # kalman, assignment (Hungarian), tracker, roi_refine
│   ├── output/                  # csv/json writer, udp streamer, recorder
│   ├── viz/                     # overlay drawing, viewer
│   └── app/                     # main.cpp, CLI
├── tests/                       # unit tests + synthetic tracking tests
├── bench/                       # throughput / latency benchmarks
├── models/                      # .onnx files (git-lfs or downloaded by script; not committed raw)
├── training/                    # Python: dataset prep, training, ONNX export
├── tools/                       # scripts: download models, convert recordings, eval
└── docs/
```

`src/sources/optitrack/` is compiled only on Windows with `-DFRUIT_WITH_OPTITRACK=ON` and
the Camera SDK found, so the project always builds on machines without it (and CMake
stops with a clear message if the option is turned on elsewhere).

---

## 5. Toolchain and dependencies

Same build on every OS: **CMake presets + Ninja + vcpkg manifest**. Only the compiler
differs.

| OS | Compiler | Preset | Camera backend (OpenCV) | GUI backend |
|---|---|---|---|---|
| Windows 10/11 x64 | MSVC (VS 2022/2026) | `msvc-*` | Media Foundation / DirectShow | Win32 |
| Linux x64 (Ubuntu 24.04+) | GCC 12+ or Clang 15+ | `linux-*` (distro packages, no vcpkg) | V4L2 | GTK 3 |
| macOS 13+ (Apple Silicon and Intel) | Apple Clang (Xcode 15+) | `macos-*` | AVFoundation | Cocoa |

Found on this machine: **Visual Studio Community 2026** (v18). CMake and Ninja are not on
the regular PATH, but VS ships both. Use the **Developer PowerShell for VS** or open the
folder in VS / VS Code with the CMake Tools extension.

**Portability rules for the code:**
- Standard C++20 only, limited to what all three standard libraries support. For example,
  avoid `<format>` for now (older Apple Clang/libc++ versions lack it); use `cv::format`
  or `snprintf`.
- `std::filesystem` for paths; never hard-code `\` separators or drive letters.
- `std::chrono::steady_clock` for timing (high resolution on all three).
- Recording files use a documented little-endian layout, so recordings move between
  machines.
- OS-specific code only inside `src/platform/<os>/` or an optional frame source, behind an
  interface, selected in CMake.
- No compiler-specific extensions in core code; warnings on (`/W4` on MSVC,
  `-Wall -Wextra -Wpedantic` on GCC/Clang) with the goal of zero warnings on all three.

| Item | Choice | Notes |
|---|---|---|
| Language | C++20 | `std::span`, `std::jthread`, designated initializers |
| Build | CMake ≥ 3.25 + Ninja, presets | VS-bundled CMake is fine |
| Packages | vcpkg (manifest mode) | Uses the vcpkg bundled with VS 2026 (`VCPKG_ROOT` set by the Developer PowerShell) |
| OpenCV | `opencv4` 4.14 via vcpkg, trimmed feature list (dnn, highgui, msmf, dshow, …) | Media Foundation reads MP4 on Windows; add `ffmpeg` only if needed. Add `contrib` later only if needed (e.g. CSRT tracker) |
| Tests | GoogleTest | |
| DNN runtime (Phase 4+) | OpenCV DNN first (CPU on every OS); ONNX Runtime later | ORT acceleration per OS: CUDA/TensorRT (Windows, Linux with NVIDIA GPU), DirectML (Windows), CoreML (macOS). No CUDA on macOS |
| Camera SDK (Phase 6) | OptiTrack Camera SDK (Windows x64 only) | Point CMake at it with `OPTITRACK_CAMERASDK_DIR` |
| Linux dependencies | apt: `libopencv-dev libgtest-dev ninja-build` | Building OpenCV's GTK backend through vcpkg on Linux means building GTK from source, which is slow and fragile, so Linux uses distro packages (OpenCV 4.6 on Ubuntu 24.04). Code must therefore stick to OpenCV APIs available since 4.6. vcpkg on Linux stays possible later (the `gtk`/`v4l` features are already in `vcpkg.json`) |
| Training (Phase 4) | Python, separate venv in `training/` | Python 3.10 or newer; `setup_env.py` and the smoke test pass on 3.14 (dev PC) and 3.12 (CI) |

---

## 6. Phased plan

Each phase ends with something runnable and a clear "done" check.

### Phase 0 — Project skeleton and toolchain
- Install vcpkg; add `vcpkg.json`, `CMakeLists.txt`, `CMakePresets.json`.
- `.gitignore` (build/, out/, models/*.onnx, recordings/), `.clang-format`, README with
  build steps.
- GoogleTest wired up with one trivial test.
- `fruitfinder` app opens the default webcam and shows frames with an FPS counter.
- Presets for Windows, Linux and macOS; per-OS OpenCV features in `vcpkg.json`.
- **GitHub Actions CI** (`windows-latest`, `ubuntu-latest`, `macos-latest`): configure,
  build with warnings as errors, run tests and an app smoke test, all headless. vcpkg
  builds use release-only triplets (`x64-windows-release`, `arm64-osx-release`) and a
  cached binary store, so OpenCV is built once (~45 min) and restored afterwards.

**Done when:** `cmake --preset <os>-release && cmake --build --preset <os>-release` works
from a clean clone on all three OSes, the webcam window opens, `ctest` passes, and CI is
green on all three.

### Phase 1 — Core types, frame sources, viewer, recorder
- Core types from §3, config loader (`default.yaml`), CLI (`--source webcam:0`,
  `--source video:path.mp4`, `--source images:dir/`, `--source replay:dir/`,
  `--source synthetic:scene.yaml`).
- `OpenCvCaptureSource` (webcam + video file), `ImageSequenceSource`. Webcam backends:
  MSMF/DirectShow (Windows), V4L2 (Linux), AVFoundation (macOS — the terminal or app must
  be granted camera permission in System Settings). Video files: MSMF on Windows,
  AVFoundation on macOS, FFmpeg on Linux (included in the distro's OpenCV package).
- Clock: steady-clock timestamps for webcam; file timestamps derived from frame index and
  file FPS (or from `CAP_PROP_POS_MSEC`).
- **Recorder + ReplaySource:** raw frames (lossless PNG or raw `.bin` blocks) plus
  `timestamps.csv`. Replay can run "as fast as possible" or "real time".
- **SyntheticSource:** draws moving fruit-like shapes (ellipses, elongated curved shapes,
  clusters of small circles) with known ground-truth paths, at any simulated fps
  (including 500+), in color or grayscale, with optional noise and motion blur. This is the
  main test bed for tracking logic and high-rate behavior before real hardware.
- Viewer: overlay drawing, pause/step/seek, toggle overlays, save snapshot.

**Done when:** all sources play through the viewer; a webcam session can be recorded and
replayed with identical timestamps; synthetic scenes write a ground-truth CSV.

**Status: done on Windows.** All five sources, config file, recorder/replay, synthetic
scenes with ground truth, and viewer controls are implemented and unit-tested.
Findings to carry forward:
- Measured (release build, dev PC, 1280×1024 Mono8): synthetic render with blur + noise
  ≈ 45 fps; render + PNG recording ≈ 16 fps; PNG replay ≈ 85 fps. (640×480 colour
  synthetic without blur ≈ 200 fps.)
- So PNG recording is far too slow for high-speed capture. Phase 5/6 needs a raw binary
  recording format written on a background thread (raw replay is then limited only by
  disk speed).
- Synthetic rendering is fine as a test source, but benchmarks must not measure the
  renderer. Pre-rendering a clip, or replaying a raw recording, gives a clean high-rate
  input.
- `Frame::image` is a fresh `cv::Mat` per frame for now (simple and safe). The buffer pool
  arrives in Phase 5.

### Phase 2 — First detectors (get something on screen fast)
Two quick detectors behind `IDetector`, both meant as starting points:

1. **ClassicalDetector** (color + shape, BGR only):
   HSV threshold per fruit from the catalog → morphology → contours → filter by area,
   circularity, aspect ratio, convexity (bananas: elongated and curved; apples/oranges:
   round; watermelon: large round/oval with stripe texture). Useful on a plain background,
   not robust in clutter. Main value: exercises the pipeline end to end.
2. **Pretrained COCO DNN detector** via OpenCV DNN (a YOLO-family model exported to
   ONNX). COCO already has *banana, apple, orange* (plus broccoli/carrot), so three of the
   targets work immediately with no training. Letterbox preprocessing, NMS, class mapping
   to `FruitClass`.

**Done when:** live webcam view shows labeled boxes for bananas/apples/oranges; detector
timing is printed per frame.

**Status: implemented on Windows; real-fruit check pending.** Classical detector, YOLOX
DNN detector (OpenCV DNN, Apache-2.0 models), detector factory, `--eval` against
synthetic ground truth, overlays and timing are in. Not yet verified: the DNN on real
fruit in front of the webcam (none was in view during testing). Findings:
- Synthetic `fruit_mix`, 300 frames: classical precision 0.84 / recall 0.66 overall.
  Orange, grape, blueberry ≥ 0.96 recall; strawberries all reported as apples (expected
  limit of colour rules); occluded watermelon recall 0.57.
- COCO YOLOX barely recognises the cartoon synthetic fruit (recall < 0.1 except orange
  0.32), though every detection it does make is correct with IoU ≈ 0.91. DNN accuracy
  must be judged on real images; synthetic scenes test the plumbing.
- Speed on the dev PC (i7-7700, 4 cores, AVX2, no discrete GPU): classical ≈ 10 ms
  (960×540), YOLOX-Nano 416 ≈ 35–40 ms, YOLOX-S 640 ≈ 220 ms per frame. OpenCV already
  uses all 4 threads; faster inference needs ONNX Runtime and/or a GPU.
- OpenCV's YAML reader keeps text after `#` on a value line as part of the value; all
  shipped YAML keeps comments on their own lines (tests load every shipped file).

### Phase 3 — Tracking v1 (correct, not yet fast)
- **Kalman filter** per track: state `[x, y, vx, vy, w, h]` (constant velocity first;
  try constant acceleration for thrown fruit). Process noise scales with real `dt`.
- **Association:** cost = 1 − IoU, combined with a Mahalanobis gate from the Kalman
  covariance; solved with the Hungarian algorithm (small in-house implementation, tested).
  Only same-class (or Unknown) matches.
- **ByteTrack-style two pass:** match high-confidence detections first, then try
  low-confidence ones against unmatched tracks. This helps with partly hidden fruit.
- **Track lifecycle:** Tentative → Confirmed after N hits within T seconds → Lost
  (coasting on prediction) → deleted after `max_coast_s`. All times in seconds.
- **Class voting:** a track's class is the confidence-weighted majority of its recent
  detections, so one wrong label doesn't flip it.
- Outputs: per-frame CSV (`t, track_id, class, x, y, vx, vy, w, h, conf, state`),
  trails drawn in the viewer.
- **Evaluation tool:** compare tracks against synthetic ground truth (and later hand-labeled
  clips) — ID switches, MOTA, IDF1, position RMSE. MOT-format export so external tools
  (e.g. TrackEval) can also be used.

**Done when:** unit tests cover the Kalman filter, Hungarian solver and lifecycle; synthetic
scenes at 30 fps *and* 500 fps track with zero ID switches when objects don't overlap; real
webcam tracking of a few fruit is stable.

**Status: implemented on Windows; real-webcam check pending.** Kalman filter, Hungarian
assignment, ByteTrack-style tracker, oracle detector, CLEAR-MOT/IDF1 metrics, `--track`,
trails, track CSV and `--eval` are in; 96 unit tests. Not done: MOT-format export (the
track CSV has the same information), real-fruit webcam check. Findings:
- With exact detections (oracle, 1 px noise) the tracker has zero ID switches on
  separated fruit at 30/120/500 fps; on 500 fps thrown fruit MOTA 0.994, IDF1 0.997,
  centre RMSE 1.2 px. Tracker cost ≈ 0.06 ms/frame with 20 tracks, so the detector,
  not the tracker, limits the frame rate.
- At high frame rates a constant-velocity Kalman filter becomes very smooth and lags
  badly after bounces/catches (lost a 14 px blueberry). Fixed with manoeuvre detection
  (covariance inflation when the normalised innovation is large), higher acceleration
  noise, and a minimum gate of one object size.
- Classical detector + tracker, 300 frames each: crossing IDF1 0.87, crowd (20 fruit)
  0.91, thrown 240 fps 0.95, occlusion 0.64 (12 ID switches).
- Occlusion handling (done). The evaluation itself was wrong first: synthetic ground
  truth had no visibility, so fruit fully behind the watermelon counted as misses and
  the oracle saw through it. Ground truth now has a pixel-exact visible fraction and
  visible box; mostly hidden fruit are ignored, detections are scored on the visible
  part, tracks on the whole fruit (clipped to the image). Then the real causes of the
  ID switches: (1) fruit stayed hidden ~1.8 s but tracks died after 1 s; (2) a lost
  track's Kalman gate grew so wide it took any detection anywhere, even of another
  class (the apple's track took over the orange); (3) in `--async` mode, template
  matching kept lost tracks alive on similar-looking fruit, and two fruit passing
  behind the same occluder swapped tracks. Fixes: lost tracks kept 3 s; after 0.3 s
  unseen they are re-identified only by a detection of their own class within one size
  + 1.5 sizes/s + 2× the predicted travel of the prediction; lost tracks no longer
  template-match (only a detection revives them); a track's class locks once the
  detector has agreed ≥ 10 times with ≥ 90 % of the votes; a track sitting on a
  detection of another class without getting one of its own is lost; tracks not
  re-detected for 0.2 s (or 3 detector periods) become lost instead of being deleted;
  a detection cut off on one side by another detection is completed to the track's
  size. Classical detector, 600 frames, IDF1 before → after (sync / async):
  occlusion 0.61 → 0.97 (24 → 0 ID switches) / 0.53 → 0.85; crowd 0.87 → 0.95 /
  0.73 → 0.84; crossing 0.92 → 0.95 / 0.69 → 0.80; fruit_mix 0.58 → 0.79 /
  0.45 → 0.67; thrown 240 fps unchanged / 0.74 → 0.84. MOTA within ±0.02 except
  occlusion and crowd async, which improved.
- Appearance cue (done, `--appearance`, on by default): per-fruit colour histogram
  (8 hue x 2 saturation bins + grey + 8 brightness; brightness only on grayscale) of the
  central 60 % of the box, sampled on at most 20x20 pixels: ~11 µs per colour detection,
  ~1.5 µs grey. Added to the matching cost (0.5 x Hellinger distance); a settled track
  (5 clean detections) or one lost > 0.3 s never takes a detection more than 0.4 away.
  Detections overlapping another detection get no signature (their box mixes two fruit).
  In `--async` mode on colour frames, template matches whose colours differ are rejected
  (not on grayscale: brightness histograms vary too much frame to frame; that check cost
  the 500 fps mono scene 12 % of its template matches). New scene `tracking_lookalike`
  (red/green apples, purple/green grapes, yellow/green pears crossing), oracle detector,
  IDF1 off → on: clean sync 0.998 = 0.998, async 0.924 → 0.898; 4 px noise + 20 %
  misses sync 0.868 → 0.885, async 0.916 → 0.976; 6 px + 35 % misses sync 0.707 →
  0.742, async 0.852 → 0.943. Classical scenes, async: crossing 0.80 → 0.89, occlusion
  0.85 → 0.95, crowd 0.84 → 0.86; sync within ±0.015 (fruit_mix 0.790 → 0.778). 500 fps
  mono: identical.
- Still open: identical-looking same-class fruit (the synthetic scenes' twin apples)
  can still swap when they cross closely; telling those apart needs motion cues.
- Synthetic data: shaded/textured rendering made the COCO YOLOX-S find synthetic
  bananas (recall 0.89) and oranges (0.67), so synthetic scenes now exercise the DNN
  path too. `tools/make_synthetic_data.cmake` renders all scenes to recordings + ground
  truth.

### Phase 4 — Custom detector for all target fruit
- **Classes:** banana, apple, orange, lemon, grape (cluster), blueberry (single + cluster),
  strawberry, pineapple, watermelon (whole and sliced?), pear — final list to be confirmed.
- **Data:**
  - Public: Open Images V7 has 9 of the 10 classes, ~4,200 usable train images after
    filtering (`training/get_openimages.py`). No blueberry boxes (only an image tag:
    ~520 tagged train images, listed for own labelling); blueberries need our own labels
    (or LVIS, licence to check).
  - Own captures: record the real scene and real fruit with the actual cameras, then label
    them (CVAT or Label Studio). Even a few hundred labeled frames from the target setup
    help a lot.
- **Training** (Python, `training/`): train a small, fast detector (YOLO-family nano/small
  size or similar), export to ONNX with a fixed input size.
  - **License rule (decided):** the product is commercial, so training code and weights
    must be permissive. Ultralytics YOLO (AGPL-3.0) is excluded. Candidates to evaluate,
    licenses to re-check at the time: YOLOX (Apache-2.0, already integrated), RT-DETR
    (lyuwenyu, Apache-2.0), NanoDet (Apache-2.0). See [THIRD_PARTY.md](THIRD_PARTY.md).
- **Grayscale variant:** train a second model (or one model) on grayscale images with
  augmentations that mimic NIR imagery (contrast/gamma changes, no hue cues), for the
  OptiTrack path.
- **Small fruit:** blueberries are ~10–15 mm. Example: a 1280-px-wide camera with a ~56°
  field of view at 2 m sees ~1.7 mm per pixel, so a blueberry is ~7 px wide. Shrinking that
  frame to a 640-px network input makes it ~3.5 px, which is too small. Options: tiled
  inference, higher input resolution, cropping to a region of interest, or putting the
  camera closer. We decide based on the real scene.
- `DnnDetector` gets a backend switch: OpenCV DNN (CPU/CUDA) or ONNX Runtime.

**Done when:** all target classes are detected on a held-out validation set with an agreed
accuracy target (e.g. mAP@0.5 per class); grayscale model is evaluated separately; per-frame
detector time is benchmarked on this machine.

**Status: data tooling and training environment done; the chain is checked end to end
on a CPU (`training/smoke_test.py`); a short CPU run on real Open Images photos works
(`training/train_cpu.py`: YOLOX-Tiny from COCO weights, 88 minutes, mAP 0.41 / AP50 0.57
on 512 held-out photos, still rising); a full (GPU) training run has not been done.**
- `fruitfinder_dataset`: domain-randomised synthetic images in COCO 2017 layout (10
  classes, colour + grayscale mix, clutter, lighting/colour jitter, motion blur, overlap
  control so every visible fruit is labelled, `--preview` for label checks). ~30 img/s.
- `training/merge_coco.py`: merges COCO datasets (synthetic, Open Images exports, own
  labels) onto the 10 classes. Tested on generated data and Open Images.
- `training/get_openimages.py`: Open Images V7 fruit subset as COCO, streamed from the
  official CSVs, with filters for labels that would mislead training (generic "Fruit"
  boxes, group boxes, depictions, tagged-but-unboxed fruit, unboxed blueberries) and an
  attribution file. Tested on the validation split (boxes checked by eye); train/test
  counted.
- `training/exps/fruit_yolox_{s,tiny}.py` + `config/models/fruit_yolox_{s,tiny}.yaml`:
  training recipe and matching runtime configs (class order checked by a unit test).
- `training/setup_env.py` + `requirements.txt`: environment (tested version ranges; PyTorch
  2.15 here, YOLOX at a pinned commit on the path, nothing compiled). `training/export_onnx.py` replaces
  YOLOX's exporter, which calls a function removed from recent PyTorch.
- `training/smoke_test.py`: synthetic data → merge → a few YOLOX training steps (CPU
  loop; YOLOX's own trainer needs CUDA, `--gpu`) → ONNX → `fruitfinder --eval`. Passes
  for both YOLOX-Tiny and YOLOX-S in about a minute on the dev PC.
- `training/train_cpu.py`: short CPU training with YOLOX's model, loader, loss and EMA,
  plus COCO mAP / per-class AP50 on the val split (YOLOX's evaluator needs CUDA);
  `--eval-only` measures any checkpoint on a CPU.
- Known gaps: synthetic pears are plain ellipses; no own footage yet. Real, labelled
  grayscale frames from the target cameras will matter most.
- **Grayscale check (2026-11-25, colour-trained models on grey input, `--mono`):** every
  detector collapses. Real photos (512 Open Images test images converted to grey, our
  CPU-trained YOLOX-Tiny): mAP 0.411 → 0.204; colour-defined fruit nearly vanish (AP50
  orange 0.39 → 0.04, strawberry 0.27 → 0.04, watermelon 0.68 → 0.04) while shape-defined
  ones hold up better (pineapple 0.50, apple 0.48, grape 0.43). Synthetic `tracking_crossing`
  recall at cutoff 0.3: YOLOX-S 0.55 → 0.12, our Tiny 0.59 → 0.11, YOLOX-Nano 0.27 → 0;
  lowering the cutoff to 0.05 only reaches ~0.29 with many false positives. The classical
  detector does not run on grey frames at all. Webcam (dim banana): tracked in 286/300
  frames in colour, 0/300 in grey. So the grayscale model is required for the OptiTrack
  path, and its training set needs grey images (converted Open Images photos as a
  start, then real frames from the cameras); orange/lemon/apple will need shape, size
  and texture cues or a colour camera.
- **Cut-and-paste synthetic data (2026-11-26):** the drawn fruit are cartoons, so
  `training/make_cutouts.py` cuts real fruit out of labelled photos (Open Images' own
  masks via HTTP range reads of its zip files, GrabCut otherwise; whole, solid fruit
  only, contact sheets for review) and `fruitfinder_dataset --cutouts=DIR
  --backgrounds=DIR` pastes them into training images (`SynthShape::Sprite`: exact,
  outline-tight boxes and visibility). From the Open Images train photos: 2,425 cutouts of
  9 classes in ~9 minutes (none for blueberry). `fruitfinder --cutouts=DIR` shows any
  synthetic scene with real fruit. With the CPU colour model on `tracking_crossing`
  (150 frames), detection recall 0.40 drawn vs 0.38 cutouts, but per class it moves a
  lot (lemon 0.12 → 0.87, banana 0.23 → 0.47, orange 0.93 → 0.39, apple 0.13 → 0.06):
  with six fruit, which cutout a fruit gets decides the score, and Open Images' labels come
  along (one "orange" cutout looks like a lemon). A/B fine-tune from the colour + grey
  CPU model (0.474 / 0.411 mAP colour / grey on held-out photos), 3,000 steps each: Open
  Images alone 0.465 / 0.393, plus 4,000 pasted images 0.453 / 0.391, so no gain from
  cutouts of the same photos on drawn backgrounds. Keep pasting for new material (own
  footage, blueberries, real-camera backgrounds) and for making test scenes look real.
- **Background detector (2026-11-25):** for the fixed-camera, plain-background set-up,
  `--detector=background` finds fruit without colour or learning: start-up median
  background, noise-adaptive difference threshold, blobs; ~1–3 ms per frame at ≤ 640 px
  working width. Grayscale `tracking_crossing` recall 0.79 / precision 0.91 (YOLOX-S
  0.12); 500 fps `highspeed_mono` in `--async`: recall 0.85 at ~420 Hz (YOLOX-Nano 0).
  Gives location only (class `unknown`); still fruit are invisible to it; touching fruit
  merge. Next: give its blobs a class (shape/size rules, or a small classifier on the crop
  run on the grayscale-trained model), and split merged blobs using the tracks.
  **Done (2026-11-26):** `--detector=blobs:SPEC` keeps every moving blob with its own box
  and names it from the model run on the motion crops (one detection scoring >= 0.6 on
  the blob; two or more split it; none leaves it `unknown`). On the grey scenes it tracks
  exactly as well as `background` (crossing MOTA 0.50, crowd 0.58, highspeed 0.36) and
  names 5-78 % of matched tracks correctly, limited by the grey model on drawn fruit. A
  first version that let the model's boxes replace blobs lost fruit (highspeed MOTA 0.17):
  the model often puts two low-score boxes with different names on one fruit, which
  looked like a split. `--eval` now reports hits without a class and the class of matched
  tracks (right / wrong / unknown).
- **Grayscale training + mono detector (2026-11-25):** the experiments turn 50 % of training
  images grey with NIR-like tone jitter (`training/exps/fruit_aug.py`); `train_cpu.py
  --gray-val` reports colour and grey mAP side by side and keeps `best.pth`. An overnight CPU
  fine-tune of the colour YOLOX-Tiny (`data/oi_gray_run`) exports to
  `models/fruit_yolox_tiny.onnx`; results to be filled in. `--mono_detector=SPEC` sends Mono8
  frames to a second detector (`MonoSwitchDetector`), and `tools\run.cmd` uses the fruit model
  for grey frames automatically when it exists, so the viewer's Mono switch changes model too.
- **Motion gate (2026-11-26):** `--detector=motion:SPEC` (`MotionGatedDetector`, `run.cmd
  -Motion`) uses the background detector's blobs to run the DNN only on windows ~3x each
  blob, at fixed network sizes (128/192/256/384 px or the model's; one loaded net per size,
  since OpenCV re-plans a net on every input-shape change), and drops detections whose box
  did not move (>= 15 % foreground). Falls back to one full-frame pass when the windows
  would cost > 60 % of one, skips the DNN when nothing moves. YOLOX-S: static_clutter MOTA
  0.39 -> 0.59 (FP 196 -> 57, same recall); tracking_thrown_240 ~830 -> ~230 ms/frame, same
  accuracy. 2x windows lost recall (context matters to the model). Still fruit are not seen.

### Phase 5 — High-rate architecture
- **Buffer pool + SPSC ring buffers:** preallocated frame buffers, no heap allocation in
  the per-frame path; capture never blocks on processing (oldest frames dropped and counted
  if the consumer falls behind).
- **Async detector:** runs on its own thread on the newest frame. Results carry the
  capture timestamp of the frame they came from.
- **Latency compensation:** when a detection from time `t_k` arrives later, match it
  against each track's *state at `t_k`* (tracks keep a short ring buffer of past states),
  apply the correction there, and re-run the fast updates made since `t_k`. Start with the
  simpler version (match against the current predicted state using a wider gate) and only
  add replay if accuracy needs it.
- **Fast per-frame refinement (between detections):** at high fps fruit move only a few
  pixels per frame, so each track searches a small window around its prediction:
  - Grayscale template match (`cv::matchTemplate`, normalized cross-correlation) with a
    slowly updated template, **or**
  - Sparse optical flow (`cv::calcOpticalFlowPyrLK`) on a few corner points inside the box,
    **or**
  - Blob centroid inside the window (when fruit contrast strongly with the background).
  Pick per scene; benchmark all three. Target: well under 100 µs per track per frame.
- **Benchmarks** (`bench/`): end-to-end per-frame latency, throughput, dropped frames,
  CPU use. Run with SyntheticSource at 240 / 500 / 1000 fps and with replayed recordings.
- **Platform layer** (`src/platform/`): raise capture/tracker thread priority and pin
  threads to cores where the OS allows it — `SetThreadPriority`/`SetThreadAffinityMask`
  on Windows, `pthread_setschedparam`/`pthread_setaffinity_np` on Linux, QoS classes on
  macOS (macOS does not support hard core pinning). Each is best-effort and falls back to
  normal priority, so nothing depends on admin/root rights.
- Optional: GPU for the detector (CUDA on Windows/Linux, CoreML via ONNX Runtime on
  macOS); a portable thread pool (or TBB) for refining many tracks in parallel. Avoid
  OpenMP as a hard dependency because Apple Clang ships without it.

**Budget reference:** 240 fps = 4.17 ms per frame, 500 fps = 2.0 ms, 1000 fps = 1.0 ms
(per camera, everything on the fast path included).

**Done when:** synthetic 500 fps grayscale stream runs in real time with no dropped frames
while the detector runs at its own slower rate, and tracking accuracy matches the
synchronous Phase 3 tracker.

**Status: implemented on Windows.** Lock-free SPSC ring (C++20 atomic wait), latest-frame
mailbox, frame pool, best-effort thread priorities (Win/Linux/macOS), template
refinement with anchor-based drift correction, latency-aware merging, catch-up tracking,
`Pipeline` class, `--async`, `--preload`, `fruitfinder_bench` (micro-benchmarks + a
deterministic latency simulation). 114 unit tests. Measured on the dev PC (i7-7700):
- 500 fps 1280×1024 grayscale, real time: 0 dropped frames, frame latency p50 ≈ 3.5 ms,
  tracking work ≈ 0.7 ms/frame for 5 tracks, template match success 100 %, 0 ID switches,
  with an emulated 35 ms detector (≈ 22 Hz) and with a 220 ms one (≈ 5 Hz).
- 240 fps 1280×720 colour with the real classical detector (≈ 28 Hz async): 0 drops,
  MOTA 0.75 / IDF1 0.86 (sync, detector every frame: 0.95 / 0.89 — only possible because
  this detector is fast).
- Micro: template refine ≈ 10–30 µs/track at small radius, ≤ ~120 µs at radius 48 px
  (coarse-to-fine search + direct NCC; before: 20–130 µs and up to ~0.6 ms);
  Kalman 0.8 µs; Hungarian 50×50 55 µs; ring 9.4 M items/s.
- Simulation (deterministic, 500 fps, detector every 34 ms): apple, blueberry, grape reach
  the start-up-limited recall at every latency from 20 to 300 ms; 0 ID switches.

Lessons (each was a real bug found with the simulation):
- Late detections must be matched against the track's position *at the detection's
  time*; tracks need per-frame position history.
- Fold late detections in as a position/size *re-anchor*, not a Kalman update — a stale
  measurement through the filter destabilised the velocity.
- When latency > detector period, corrections overlap: apply each correction to the
  history too, or later merges count it twice.
- Templates blended every frame drift (~0.4 px/frame on smooth fruit): re-align on the
  anchor template from the last detection; re-cut templates from the *newest* frame
  (the detection frame's appearance is stale for spinning fruit).
- Tracks born from late detections need catch-up through recent frames (bounded to 24
  steps, ≤ ~18 ms), and timeouts must count from when a detection *arrives*.

Known limits / next steps:
- Box *size* only comes from detections, so fast-spinning elongated fruit (banana) have
  stale box shapes at high latency (centre is fine, IoU suffers).
- Crossing fruit can pull a template onto the wrong fruit until the next detection. Now
  bounded: a class-locked track on another fruit's detection is dropped to lost at once,
  and any track not re-detected for 0.2 s (or 3 detector periods) is lost (it keeps its
  id for a later detection).
- ~~New tracks need two detections: start-up delay ≈ latency + detector period~~ done for
  slow detectors: when the detector's period or its result's delay is ≥ 0.1 s, one
  detection scoring ≥ 0.7 confirms a new track (`confirm_single_slow_s`,
  `confirm_single_score`). Simulation, 500 fps: 100 ms latency MOTA 0.41 → 0.47,
  300 ms 0.02 → 0.15 (IDF1 0.11 → 0.48); fast detectors unchanged; random false boxes
  (oracle, scores 0.2–0.6) don't get through. Real-time 220 ms runs: MOTA ~0.07–0.26 →
  ~0.36–0.39 (few detections per clip, so noisy).
- ~~Large search windows cost up to ~0.6 ms/track~~ done: coarse-to-fine search (1/2 or
  1/4 resolution first, best 2 coarse peaks refined at full template resolution) and a
  direct integer NCC instead of OpenCV's DFT-based matchTemplate for small searches
  (this OpenCV build has no IPP, so matchTemplate always took the DFT path). Worst case
  0.63 → 0.12 ms/track; tracker step() 2–2.7× faster in the simulation (e.g. 0.77 →
  0.28 ms/frame at 500 fps); accuracy equal or slightly better (240 fps classical async:
  MOTA 0.76 / IDF1 0.86). `RefineConfig::coarse_to_fine = false` restores exhaustive
  search; a unit test checks both give the same match.
- Raw binary recording on a background thread (PNG is too slow) — needed for Phase 6.

### Phase 6 — OptiTrack Camera SDK integration
- `OptiTrackSource` implementing `IFrameSource`:
  - Initialize the camera manager, enumerate cameras, choose by serial number from config.
  - Set the video mode to **grayscale** (raw or MJPEG, depending on bandwidth and fps) —
    *not* object/centroid mode, which only reports bright IR blobs.
  - Configure frame rate, exposure, threshold, gain, IR LED ring on/off/intensity, and the
    IR filter switch on models that have one (switching to visible light helps fruit
    contrast).
  - Copy (rasterize) each SDK frame into a pooled `cv::Mat`, use the hardware timestamp and
    frame ID, detect dropped frames from gaps in frame IDs, release the SDK frame quickly.
- **Multi-camera sync:** use the SDK's frame-sync / frame-group support so frames from
  all cameras share one timestamp.
- **Record + replay:** OptiTrack sessions saved in the Phase 1 replay format, so every
  later algorithm change can be tested on real high-speed footage without the hardware.
- **Practical notes:** Motive and the Camera SDK cannot control the cameras at the same
  time — close Motive first. Short exposures at high fps need a lot of light; check motion
  blur on real fruit early.
- **Optional "marker mode":** small retroreflective markers stuck on fruit, tracked with the
  camera's on-board object mode, give very cheap, very accurate positions. This is a great
  **ground truth** source for measuring how accurate the markerless tracker is.

Exact class and function names will be taken from the installed Camera SDK version's
headers and samples when we get here.

**Linux and macOS.** The Camera SDK only runs on Windows, so OptiTrack data reaches the
other OSes in two ways:
1. **Recordings** (already covered): capture on Windows, replay anywhere. Fine for
   development and offline analysis.
2. **Live, over the network:** a small `fruitfinder-capture` program on the Windows
   machine pulls frames from the SDK and streams them (raw grayscale + timestamps, or ROI
   crops) over a dedicated wired network link. A `NetworkSource` on Linux/macOS receives
   them. Bandwidth check: 1280×1024 8-bit at 240 fps is ~315 MB/s, which is more than
   gigabit Ethernet carries, so full frames need 10 GbE, a lower rate/resolution, MJPEG
   compression, or ROI-only streaming. An alternative split is to run the fast tracker on
   the Windows machine and stream only track results (tiny packets) to the other OS.
   Which split is right depends on where the output is needed (open question).

**Done when:** live grayscale frames from at least one OptiTrack camera at its full rate
flow through the tracker with no drops on Windows; a session is recorded on Windows and
replays identically on all three OSes.

**Status: partly done.**
- Done: raw recording format (`frames.bin`) written on a background thread with
  recycled buffers and drop counting; raw replay with seeking and truncated-file
  recovery; `--record` in async mode. Measured (1280×1024 mono): raw keeps up with
  500 fps (queueing at ~2300 fps), raw replay ~690 fps; PNG ~30 fps.
- Written, **not compiled or tested** (no SDK/camera here): `OptiTrackSource`
  (`optitrack[:SERIAL]`): grayscale/MJPEG mode, frame rate, exposure, IR LEDs, filter
  switch, hardware frame ids/timestamps, drop detection from frame-id gaps. CMake finds
  the SDK via `OPTITRACK_CAMERASDK_DIR`. A stub keeps other builds working.
- Done: live frame streaming between machines over TCP: `--serve=PORT` on the capture
  side (any source, sync or async; one client at a time, newest wins; drops frames
  rather than slowing capture) and `--source=net:HOST:PORT` on the processing side.
  Portable non-blocking TCP socket; protocol v1 in `frame_stream.hpp`. Measured on
  loopback: 1280×720 colour at 240 fps (660 MB/s) through the async pipeline with 0
  client drops, latency p50 0.7 ms; transport alone ~590 fps (1.6 GB/s). Raw frames
  only (no compression or ROI streaming yet).
- Found and fixed while testing it: in `--async` mode, timestamps going backwards
  (looped files, restarted streams) left old frames in the catch-up window forever,
  draining the frame pool so nearly every frame was dropped. Drops are now reported
  split into "queue full" and "no free frame buffer".
- Not done: multi-camera sync (SDK frame groups), verifying against the real SDK and
  cameras, and a real two-machine network test.

### Phase 7 — Multi-camera 3D (optional, depends on goals)
- Calibration: export the camera calibration from Motive, or calibrate ourselves with
  OpenCV (checkerboard/ChArUco, `stereoCalibrate` / multi-view bundle adjustment).
- Match the same fruit across views (epipolar constraint + class + size), triangulate
  (`cv::triangulatePoints`, or least squares for >2 cameras).
- 3D Kalman tracker with fruit position in mm; size prior from the catalog to reject bad
  matches.

### Phase 8 — Outputs and integration
- UDP stream of tracks (simple binary or JSON packets; OSC if it will feed creative tools).
- Logging: CSV/JSON + optional saved video with overlays.
- Runtime controls: change thresholds, toggle classes, start/stop recording from the
  viewer.

**Status: track output done on Windows.**
- `ITrackSink` with CSV, JSON Lines and UDP sinks, used by both sync and `--async`
  modes (`--tracks_csv`, `--tracks_json`, `--udp=HOST:PORT`, `--udp_format`).
- Portable UDP socket (Winsock / BSD sockets, IPv4 + IPv6, broadcast allowed) in
  `platform/`, reusable for the Phase 6 network frame source.
- Binary wire format v1 (little-endian, MTU-sized datagrams, sequence numbers, frame
  heartbeat) with encoder/decoder, specified in `track_output.hpp`.
- Receivers: `fruitfinder_listen` (C++) and `tools/receive_tracks.py` (Python stdlib).
- Measured: 500 fps, 5 tracks, loopback: 0 datagrams lost, no measurable latency cost.
- Not done: OSC, saved video with overlays, runtime controls. Output is in image pixels;
  world units need camera calibration (Phase 7).

---

## 7. Testing strategy

| Level | What | How |
|---|---|---|
| Unit | Kalman, Hungarian, gating, lifecycle, ring buffer, config parsing | GoogleTest, runs every build |
| Synthetic tracking | Full pipeline on generated scenes with exact ground truth | Scenes at 30/240/500/1000 fps: crossing paths, occlusion, fast motion, clusters |
| Recorded regression | Real clips (webcam, later OptiTrack) with labeled ground truth | Metric thresholds: IDF1, ID switches, RMSE must not get worse |
| Performance | Per-stage timings, end-to-end latency, drop count | `bench/` executables, results saved as CSV |
| Cross-platform | Everything above except live cameras, on Windows, Linux, macOS | GitHub Actions matrix on every push; tests never need a camera or a display (synthetic/replay sources, `--headless`) |

---

## 8. Main risks and how we handle them

| Risk | Impact | Mitigation |
|---|---|---|
| OptiTrack cameras are monochrome NIR — no color | Classes that look alike in gray (lemon/orange/apple) get confused | Grayscale-trained model; shape + size priors; IR filter switch where available; color camera for classification if needed |
| Tiny fruit (blueberries, single grapes) | Missed detections | Tiling, ROI crops, higher input resolution, camera placement |
| Detector too slow for camera rate | — (expected) | Async detector + fast per-frame tracker (Phase 5) |
| Motion blur at short exposure | Bad detection on fast fruit | Lighting, IR LEDs, exposure tuning, blur augmentation in training |
| Clusters and occlusion (grapes, piles) | Merged/split tracks | Decide "cluster" vs "single" classes up front; ByteTrack low-score pass |
| Camera SDK specifics (version, licensing, Windows-only) | Integration delays | Keep it behind `IFrameSource`; develop everything else on replay data |
| Non-permissive licenses (e.g. AGPL models) | Blocks commercial distribution | Permissive-only rule; inventory in THIRD_PARTY.md; Ultralytics excluded |
| Slow CPU inference (YOLOX-S ≈ 220 ms on dev PC) | Detector rate far below camera rate | Async detector (Phase 5), smaller models, ONNX Runtime, GPU |
| Camera SDK is Windows-only | No live OptiTrack capture on Linux/macOS | Recordings + `NetworkSource` from a Windows capture PC (Phase 6) |
| Platform drift (code works on one OS only) | Late surprises | 3-OS CI from Phase 0; portability rules in §5 |
| No NVIDIA GPU path on macOS | Slower detector on Mac | CoreML via ONNX Runtime; async detector design tolerates a slower detector |
| Long vcpkg builds (OpenCV ~45 min per OS) | Slow CI and first setup | vcpkg binary cache in CI; trimmed OpenCV feature list |

---

## 9. Open questions (answers change the plan)

1. **Which OptiTrack cameras** (Prime 13 / Prime x 22 / Slim / Flex / Prime Color)?
   Mono vs color and max grayscale fps decide a lot of Phase 4–6.
2. **2D or 3D?** One camera giving image positions, or several cameras giving 3D positions?
3. **What does the scene look like?** Fruit on a table / conveyor / being thrown / in
   someone's hands? Background, lighting, distance from camera, how many fruit at once?
4. **What frame rate is actually needed** (240? 500? 1000?) and how much latency is
   acceptable?
5. **GPU available on the target machine?** (Model and VRAM — decides OpenCV DNN CPU vs
   CUDA/TensorRT.) The dev PC has none (Intel HD 630 only).
6. **Clusters:** should a bunch of grapes be one object or each grape tracked?
7. **Who consumes the output** (another program, a robot, logging for analysis)?
8. **Final fruit list** — anything beyond the ones above (mango, kiwi, peach, cherry…)?
9. **Live OptiTrack on Linux/macOS:** is it needed, or is "capture on Windows, replay or
   receive results elsewhere" enough? If needed live, where should the tracking itself
   run — the Windows capture PC or the Linux/Mac machine?
10. **Mac hardware:** Apple Silicon, Intel, or both? (Decides the macOS build targets and
    whether a universal binary is worth it.)

---

## 10. Immediate next steps

Done (details in each phase's *Status*):

- ~~Phase 0: CMake + vcpkg skeleton, tests, GitHub Actions CI~~ — CI builds and runs all
  tests on Windows, Linux and macOS.
- ~~Phase 1: core types, sources (synthetic, replay, …), recorder~~.
- ~~Phase 2: classical detector and COCO YOLOX detector~~.
- ~~Phase 3: tracking~~, including occlusion handling (re-identification, class lock,
  partly hidden fruit) and the colour appearance cue (`--appearance`); evaluation is
  visibility-aware.
- ~~Phase 5: high-rate architecture~~ (async pipeline, template refinement, latency
  compensation, coarse-to-fine search).
- ~~Phase 6 (part): raw recording, network frame streaming~~ (`--serve`, `net:`).
- ~~Phase 4 (part): synthetic data tooling and training recipe~~.
- ~~Phase 8 (part): track output~~ (CSV, JSON Lines, UDP).

Next, roughly in order (what each needs in brackets):

1. **Local setup: build, run and train on your own machine.** Goal: someone with a fresh
   clone can build, test, run and start a training run using only the README and
   `training/README.md`, without help. So far everything has been built and run from
   developer scripts and CI; nobody has followed the docs from scratch, and the
   training recipe has never been run. [your PC; for training, Python 3.10+]
   - **Build from a fresh clone** with `tools\run.cmd` (Windows) or the Linux/macOS
     presets. Note every snag: missing prerequisites, CMake/Visual Studio versions,
     vcpkg location, the ~50-minute first OpenCV build, error messages. Fix the scripts
     or the README where it trips.
   - **Run checklist:** `ctest` passes; viewer on a synthetic scene; webcam with
     `classical` and `yolox-s` (model download); `--eval` on a scene; `--record` then
     replay; `--tracks_csv`. Each a one-line command in the README that works as written.
   - **Training environment:** a Python virtual environment with pinned versions of
     PyTorch (CPU build here, CUDA build on a GPU machine), YOLOX and the export
     dependencies (onnx, onnxsim). Check YOLOX installs on Windows (it may need the C++
     build tools) and on Linux. Write it down as a requirements file plus setup steps.
   - **Training smoke test (works on CPU):** one script that runs the whole chain on a
     tiny set: `fruitfinder_dataset` (a few hundred images) → `merge_coco.py` → a few
     YOLOX training iterations → ONNX export → `--detector=dnn:` loads the model and
     `--eval` runs on `fruit_mix`. The accuracy is meaningless; the point is to prove the
     recipe, the class order and the ONNX format before spending GPU time.
   - **Done when:** the build, the run checklist and the training smoke test all work by
     following the docs, on Windows and on at least one of Linux/macOS; then real training
     (step 4) only needs data and a GPU.
   - **Status (Windows, dev PC):** fresh clone builds with `tools\run.cmd` alone (no
     CMake on PATH needed); README *First checks* all pass (tests via the new `-Test`,
     viewer, eval, YOLOX-S download, record/replay, tracks CSV); `setup_env.py` and the
     smoke test pass. Fixed on the way: `merge_coco.py` broke on Windows drive letters
     and on re-runs; YOLOX's exporter fails on current PyTorch (own `export_onnx.py`);
     PyTorch's install needs a short folder when Windows long paths are off (checked by
     `setup_env.py`); `fruitfinder` now exits with an error and a hint when a camera
     delivers no frames. Second pass (2026-11-24, `build\vs` configured from scratch with
     VS 2026's bundled CMake 4.3.1 and vcpkg): `-Test` 157/157, every *First check*,
     `setup_env.py` and the smoke test pass (Python 3.14.6); the webcam now delivers frames
     (640x480, ~27 fps) — the earlier 0xC00D3704 was the camera being busy. Config files with
     a UTF-8 byte-order mark (PowerShell 5.1 `Set-Content`/`Out-File -Encoding utf8`) failed
     to parse; all config readers now go through `openConfigFile`, which accepts it. **Left:** your
     own pass through the docs; the live viewer on the webcam with real fruit (step 2);
     Linux/macOS runs of the docs; `--gpu` mode on a GPU machine. CI now runs
     `setup_env.py` and the smoke test on Windows, Linux and macOS (Python 3.12;
     requirements are version ranges so every OS/Python finds wheels): pending the next
     push.
2. Real-fruit check of detection + tracking in front of a webcam: first real-world
   numbers for the classical and COCO detectors and the tracker settings [webcam, fruit].
   **Tooling done (2026-11-26):** `--truth=LABELS` makes `--eval` score any source
   (recordings, videos, image folders; sync and async) against hand labels: CVAT's
   *MOT 1.1* export or a ground-truth CSV (README, *Scoring real footage*). Left: record
   and label real clips (crossings, occlusion, throws), then measure.
3. Phase 6: compile and run the OptiTrack source against the Camera SDK; record real
   high-speed sessions for replay [Windows PC with the Camera SDK and a camera].
4. Phase 4: gather real images (Open Images + own footage, including grayscale frames
   from the OptiTrack cameras), train the custom detector, export ONNX, measure
   per-class accuracy on real images [NVIDIA GPU machine; footage from step 3].
   **Tooling done (2026-12-02):** `fruitfinder_dataset --footage=SOURCE --truth=LABELS`
   turns a labelled recording (the same CVAT MOT 1.1 / CSV labels `--truth` scores) into a
   COCO set for `merge_coco.py`: grey frames stay one-channel PNG, `--every` thins near-copy
   frames, `--val` holds out the end of the clip as one block, occluded boxes are kept,
   frames without fruit are kept as negatives (training/README.md, *Your own footage*).
   Checked end to end on a recorded 500 fps grey scene. Left: record and label real
   OptiTrack clips, then fine-tune the grey model on them and score it on a held-out clip.
5. Phase 6: multi-camera sync (SDK frame groups) [two or more cameras].
6. Real two-machine test of frame streaming (bandwidth, drops) [second PC, wired link].
7. Small fruit: tiled or ROI inference for blueberries/single grapes, decided on the
   real scene [real footage].
   **Tiling done (2026-12-02):** `--detector=tiled:SPEC` (`TiledDetector`) runs SPEC on
   overlapping full-resolution tiles plus one full-frame pass; tile boxes cut by an inner
   tile edge (or stopping short of it inside a bigger same-class full-frame box) are
   dropped, duplicates merged, one class per fruit. `--tile_zoom` enlarges the tiles,
   `--tile_roi` limits them to where small fruit can be. On the new `small_fruit` scene
   (1280x1024, 24-64 px fruit, YOLOX-S COCO): recall 0.21 full frame -> 0.39 tiled ->
   0.95 at zoom 2 (precision 1.00; MOTA 0.20 -> 0.92), at ~7 / ~21 passes per frame; big
   fruit unchanged (`fruit_table`). Left: no model knows blueberries yet (Open Images has
   no boxes; label them, or synthetic/cutout data), and the zoom, ROI and cost need
   choosing on real footage (with `--async` the template tracker covers the slow passes).
8. Phase 8: OSC output, saved video with overlays, runtime controls — only if needed
   (open question 7: who consumes the output).
9. Phase 7 (optional): multi-camera 3D [calibration; open question 2].
10. Tracking, if real footage shows it matters: motion cues for identical-looking
    same-class fruit crossing closely; box size between detections for fast-spinning
    elongated fruit (banana).
