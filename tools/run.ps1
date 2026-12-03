<#
.SYNOPSIS
    Builds Fruit-Finder if needed and runs it with fruit tracking on (Windows).

.DESCRIPTION
    One command from a plain PowerShell window, no Developer PowerShell needed:
      1. uses the CMake on PATH (standalone install), or Visual Studio's own CMake if there is none,
      2. uses VCPKG_ROOT if set, otherwise the vcpkg that ships with Visual Studio,
      3. configures the CMake preset the first time and rebuilds what changed,
      4. downloads the YOLOX models if a DNN detector is chosen and they are missing,
      5. runs fruitfinder with --track and the options given.

    The default presets (vs-release, vs-debug) use CMake's Visual Studio generator: CMake
    finds the MSVC compiler by itself, so no developer shell, vcvars or Ninja is involved.
    Visual Studio (or the Build Tools) with the C++ workload must still be installed, as it
    is the compiler. A Visual Studio 2026 install needs CMake 4.2 or newer.
    The msvc-* presets build with Ninja instead; for those the script loads the MSVC
    environment itself.

    The very first build compiles OpenCV through vcpkg (about 50 minutes); later runs
    reuse vcpkg's binary cache and only rebuild what changed.

.PARAMETER Source
    Frame source: "synthetic:SCENE.yaml", "webcam:0", "video:PATH", "images:DIR",
    "replay:DIR", "net:HOST:PORT" or "optitrack". Default: the fruit-crossing test scene.

.PARAMETER Detector
    auto (default): yolox-s. On real webcam scenes it beats our CPU-trained fruit-colour
    model (a green banana, backlit: 0.82 against nothing at 416 px), so it is the default
    even where models/fruit_colour_tiny.onnx exists; pass -Detector fruit-colour for that.
    fruit-colour (our YOLOX-Tiny trained on the CPU on real colour photos, 9 classes:
    models/fruit_colour_tiny.onnx, not downloadable, see training/README.md), yolox-s (COCO
    model: banana, apple, orange; downloaded on first use), yolox-nano, fruit (our
    YOLOX-Tiny trained on all 10 classes in colour and grey: models/fruit_yolox_tiny.onnx),
    classical (colour rules, all 10 classes but easily fooled), oracle, none, or anything
    fruitfinder accepts (dnn:CONFIG.yaml, MODEL.onnx). The colour-only models (COCO and
    fruit-colour) lose most of their accuracy on grayscale, so when models/fruit_yolox_tiny.onnx
    exists, grayscale frames (viewer Mono / m key, --mono) go to it instead
    (--mono_detector; pass --mono_detector=none to turn that off).

.PARAMETER Webcam
    Shortcut for -Source webcam:0.

.PARAMETER Eval
    Print detection and tracking scores (MOTA, IDF1, ...) at the end. Synthetic sources only.

.PARAMETER Headless
    No viewer window; runs as fast as possible. Use with -Frames.

.PARAMETER Frames
    Stop after this many frames (0 = until the source ends or the window is closed).

.PARAMETER Preset
    vs-release (default), vs-debug, msvc-release or msvc-debug.

.PARAMETER Rebuild
    Delete the preset's build folder first (vcpkg's binary cache is kept).

.PARAMETER NoBuild
    Skip the build step and run the existing executable.

.PARAMETER Test
    Build, then run the unit tests (ctest) instead of fruitfinder.

.PARAMETER Motion
    Fixed camera: the detector only looks where something moved against a learned picture
    of the empty scene (small crops, so it runs much faster), and detections on things that
    never move are dropped (fruit pictures, look-alikes). Fruit lying still from the start are
    not found. Same as --detector=motion:SPEC.

.PARAMETER Sync
    Live sources (webcam, net:, optitrack) use the async pipeline by default, so the view
    stays at the camera's frame rate with a slow detector. -Sync runs them synchronously
    instead (one detection per shown frame; the viewer's pause/record/seek keys work).

.EXAMPLE
    .\tools\run.ps1
    Synthetic fruit crossing paths, default detector (see -Detector), tracker, viewer.

.EXAMPLE
    .\tools\run.ps1 -Webcam
    Live webcam with the default detector. Add -Detector yolox-s for the COCO model, or
    -Detector classical for the colour-rule detector.

.EXAMPLE
    .\tools\run.ps1 -Source synthetic:config/scenes/tracking_occlusion.yaml -Eval -Headless -Frames 600

.EXAMPLE
    .\tools\run.ps1 -Test
    Build and run the unit tests.

.EXAMPLE
    .\tools\run.ps1 -Source video:clips/apples.mp4 --tracks_csv=tracks.csv --udp=127.0.0.1:9870
    Any other argument (fruitfinder's own --options) is passed to fruitfinder unchanged.

.NOTES
    Where PowerShell's execution policy blocks scripts, use tools\run.cmd with the same options.
#>
# PositionalBinding off: anything that is not one of these options goes to fruitfinder.
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Source = "synthetic:config/scenes/tracking_crossing.yaml",
    [string]$Detector = "auto",
    [switch]$Webcam,
    [switch]$Eval,
    [switch]$Headless,
    [int]$Frames = 0,
    [ValidateSet("vs-release", "vs-debug", "msvc-release", "msvc-debug")]
    [string]$Preset = "vs-release",
    [switch]$Rebuild,
    [switch]$NoBuild,
    [switch]$Test,
    [switch]$Sync,
    [switch]$Motion,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

# vs-* presets share one multi-config build folder; the exe lands in a per-config subfolder.
if ($Preset -like "vs-*") {
    $UseVsGenerator = $true
    $ConfigurePreset = "vs"
    $BuildDir = Join-Path $Root "build\vs"
    $Exe = Join-Path $BuildDir "$(if ($Preset -eq 'vs-debug') { 'Debug' } else { 'RelWithDebInfo' })\fruitfinder.exe"
} else {
    $UseVsGenerator = $false
    $ConfigurePreset = $Preset
    $BuildDir = Join-Path $Root "build\$Preset"
    $Exe = Join-Path $BuildDir "fruitfinder.exe"
}

function Write-Step([string]$msg) { Write-Host "==> $msg" -ForegroundColor Cyan }

# ---------------------------------------------------------------- toolchain
function Find-VisualStudio {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "No Visual Studio or Build Tools found. CMake needs a C++ compiler: install Visual Studio 2022/2026 (or the Build Tools) with the 'Desktop development with C++' workload."
    }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) {
        throw "Visual Studio has no C++ compiler. Add the 'Desktop development with C++' workload in the Visual Studio Installer."
    }
    return @{ Path = $vs; VsWhere = $vswhere }
}

function Initialize-Toolchain {
    $vs = Find-VisualStudio

    if ($UseVsGenerator) {
        # Plain CMake: prefer the one on PATH, fall back to the copy inside Visual Studio.
        if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
            $vsCmake = Join-Path $vs.Path "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
            if (-not (Test-Path (Join-Path $vsCmake "cmake.exe"))) { throw "cmake not found. Install CMake from https://cmake.org/download/ (add it to PATH)." }
            $env:PATH = "$vsCmake;$env:PATH"
        }
    } elseif (-not ($env:VSCMD_ARG_TGT_ARCH -eq "x64" -and (Get-Command cl.exe -ErrorAction SilentlyContinue))) {
        # Ninja presets need the compiler environment of a developer shell.
        Write-Step "Loading the MSVC environment from $($vs.Path)"
        $vcvars = Join-Path $vs.Path "VC\Auxiliary\Build\vcvars64.bat"
        # vcvars64.bat calls vswhere by name, so put it on PATH to avoid a harmless warning.
        $env:PATH = "$(Split-Path $vs.VsWhere);$env:PATH"
        cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
            if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
        }
        foreach ($tool in "cl", "ninja", "cmake") {
            if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool not found after loading $vcvars." }
        }
    }

    if (-not $env:VCPKG_ROOT) {
        $bundled = Join-Path $vs.Path "VC\vcpkg"
        if (-not (Test-Path (Join-Path $bundled "scripts\buildsystems\vcpkg.cmake"))) {
            throw "VCPKG_ROOT is not set and this Visual Studio has no bundled vcpkg. Install the 'vcpkg package manager' component or clone https://github.com/microsoft/vcpkg and set VCPKG_ROOT."
        }
        $env:VCPKG_ROOT = $bundled
    }
    $cmakeExe = (Get-Command cmake).Source
    Write-Step "CMake: $cmakeExe ($((& $cmakeExe --version | Select-Object -First 1) -replace 'cmake version ', ''))"
    Write-Step "vcpkg: $env:VCPKG_ROOT"
}

function Invoke-Checked([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)." }
}

# ---------------------------------------------------------------- build
Push-Location $Root
try {
    if (-not $NoBuild) {
        Initialize-Toolchain

        if ($Rebuild -and (Test-Path $BuildDir)) {
            Write-Step "Removing $BuildDir"
            Remove-Item -Recurse -Force $BuildDir
        }
        # Configured = the generator wrote its build files (a failed configure leaves none).
        $configured = (Test-Path (Join-Path $BuildDir "build.ninja")) -or
                      [bool](Get-ChildItem -Path $BuildDir -Filter "*.sln*" -File -ErrorAction SilentlyContinue)
        if (-not $configured) {
            Write-Step "Configuring preset $ConfigurePreset (first time without vcpkg's cache: OpenCV is compiled, about 50 minutes)"
            Invoke-Checked "CMake configure" { cmake --preset $ConfigurePreset }
        }
        Write-Step "Building $Preset"
        Invoke-Checked "Build" { cmake --build --preset $Preset }
    }
    if (-not (Test-Path $Exe)) { throw "$Exe not found. Run without -NoBuild first." }

    if ($Test) {
        if (-not (Get-Command ctest -ErrorAction SilentlyContinue)) { Initialize-Toolchain }
        Write-Step "Running the unit tests (ctest --preset $Preset)"
        & ctest --preset $Preset
        exit $LASTEXITCODE
    }

    # ---------------------------------------------------------------- detector
    $colourFruitModel = "dnn:config/models/fruit_colour_tiny.yaml"
    $haveColourFruitModel = Test-Path "models\fruit_colour_tiny.onnx"
    if ($Detector -eq "auto") {
        # The COCO model: only banana, apple and orange, but far more reliable on real
        # scenes than our CPU-trained colour model (see .PARAMETER Detector).
        $Detector = "yolox-s"
    }
    $detArg = switch ($Detector) {
        "yolox-s"      { "dnn:config/models/yolox_s_coco.yaml" }
        "yolox-nano"   { "dnn:config/models/yolox_nano_coco.yaml" }
        "fruit"        { "dnn:config/models/fruit_yolox_tiny.yaml" }
        "fruit-colour" { $colourFruitModel }
        default        { $Detector }
    }
    $fruitModel = "dnn:config/models/fruit_yolox_tiny.yaml"
    $haveFruitModel = Test-Path "models\fruit_yolox_tiny.onnx"
    if ($detArg -eq $fruitModel -and -not $haveFruitModel) {
        throw "models\fruit_yolox_tiny.onnx not found: train and export it first (training/README.md)"
    }
    if ($detArg -eq $colourFruitModel -and -not $haveColourFruitModel) {
        throw "models\fruit_colour_tiny.onnx not found: train and export it first (training/README.md, 'No GPU yet')"
    }
    $needsCocoModels = $detArg -in @("dnn:config/models/yolox_s_coco.yaml", "dnn:config/models/yolox_nano_coco.yaml")
    if ($needsCocoModels -and -not ((Test-Path "models\yolox_s.onnx") -and (Test-Path "models\yolox_nano.onnx"))) {
        Write-Step "Downloading YOLOX models"
        if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { Initialize-Toolchain }
        Invoke-Checked "Model download" { cmake -P tools/download_models.cmake }
    }

    # ---------------------------------------------------------------- run
    if ($Webcam) { $Source = "webcam:0" }
    $detSpec = if ($Motion -and $detArg -ne "none") { "motion:$detArg" } else { $detArg }
    $runArgs = @("--source=$Source", "--detector=$detSpec", "--track")
    # Live sources run the async pipeline: the tracker follows the fruit at the camera's
    # frame rate while a slow detector (YOLOX-S: ~0.3 s per frame on a CPU) runs beside it.
    # Files and synthetic scenes stay synchronous (every frame in order, repeatable scores).
    $live = $Source -match '^(webcam|net|optitrack)'
    if ($live -and -not $Sync -and $detArg -ne "none" -and ($ExtraArgs -notcontains "--async")) {
        $runArgs += "--async"
    }
    # Colour-only models collapse on grayscale; hand grey frames to the grey-trained fruit model.
    $userMonoDet = $ExtraArgs | Where-Object { $_ -like "--mono_detector*" }
    if ($haveFruitModel -and -not $userMonoDet -and
        $detArg -in @("dnn:config/models/yolox_s_coco.yaml", "dnn:config/models/yolox_nano_coco.yaml", $colourFruitModel)) {
        $runArgs += "--mono_detector=$fruitModel"
    }
    if ($Eval) { $runArgs += "--eval" }
    if ($Headless) { $runArgs += @("--headless", "--speed=0") }
    if ($Frames -gt 0) { $runArgs += "--frames=$Frames" }
    if ($ExtraArgs) { $runArgs += ($ExtraArgs | Where-Object { $_ -ne "--" }) }

    Write-Step "fruitfinder $($runArgs -join ' ')"
    if (-not $Headless) { Write-Host "    Close the window or press Esc / q to stop." }
    & $Exe @runArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
