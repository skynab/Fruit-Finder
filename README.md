# Fruit-Finder

Real-time detection and tracking of fruit (bananas, apples, grapes, blueberries,
pineapples, watermelons, …) in C++ with OpenCV. It is developed on ordinary video sources
first and designed to scale to high-frame-rate tracking with OptiTrack's Camera SDK.

See [PLAN.md](PLAN.md) for the architecture and phased roadmap.

**Status:** Phase 0 — project skeleton and webcam viewer.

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
.\build\msvc-release\fruitfinder.exe
```

On Linux/macOS: `./build/linux-release/fruitfinder` (or `macos-release`).

| Option | Default | Meaning |
|---|---|---|
| `--camera=N` | `0` | Camera index |
| `--backend=any\|msmf\|dshow\|v4l2\|avfoundation` | `any` | OpenCV capture backend |
| `--width=W --height=H` | camera default | Requested resolution |
| `--frames=N` | `0` (no limit) | Stop after N frames |
| `--headless` | off | No window; print FPS to the console |

Keys in the viewer: **q** / **Esc** quit, **space** pause, **s** save a snapshot PNG.

## Layout

```
include/fruitfinder/   public headers
src/core/              core utilities (clock, FPS counter, …)
src/app/               the fruitfinder executable
tests/                 GoogleTest unit tests
```
