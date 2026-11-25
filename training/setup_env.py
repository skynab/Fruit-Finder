#!/usr/bin/env python3
"""Set up the Python environment for training Fruit-Finder's detector (Windows, Linux, macOS).

Creates a virtual environment (default: training/.venv), installs PyTorch (CPU build by
default, or a CUDA build with --torch=cu128 etc.), the packages in requirements.txt, and a
pinned YOLOX checkout (Apache-2.0) in training/.yolox. YOLOX is put on the environment's
path rather than pip-installed, so no C++ extension is compiled (YOLOX falls back to
pycocotools for evaluation).

    python training/setup_env.py                 # CPU (enough for smoke_test.py)
    python training/setup_env.py --torch=cu128   # NVIDIA GPU, CUDA 12.8 build of PyTorch

Then run training/smoke_test.py with the environment's Python (printed at the end).
Needs Python 3.10 or newer and git. Re-running is safe: finished steps are skipped
unless --force is given.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# YOLOX main branch, 2025-06-08 (the last release, 0.3.0, is from 2022). Apache-2.0.
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX"
YOLOX_COMMIT = "6ddff4824372906469a7fae2dc3206c7aa4bbaee"

# Tested with torch 2.15.0 + torchvision 0.29.2 (Python 3.11+; Python 3.10 gets 2.14.1).
# Capped because export_onnx.py uses PyTorch's older ONNX exporter (opset 11, which OpenCV
# reads), which PyTorch has deprecated: raise the cap after checking smoke_test.py passes.
TORCH_PACKAGES = ["torch>=2.4,<2.16", "torchvision>=0.19,<0.30"]


def run(cmd, **kw):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def venv_site_packages(py: Path) -> Path:
    out = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                         check=True, capture_output=True, text=True)
    return Path(out.stdout.strip())


# PyTorch's wheel holds files ~155 characters deep below the environment folder. Windows
# limits paths to 260 characters unless long paths are enabled (off by default).
TORCH_DEEPEST = 160


def check_windows_path_length(venv: Path):
    if os.name != "nt":
        return
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
            if winreg.QueryValueEx(k, "LongPathsEnabled")[0] == 1:
                return
    except OSError:
        pass
    if len(str(venv)) + TORCH_DEEPEST < 259:
        return
    sys.exit(f"The environment path is too long for PyTorch's files ({len(str(venv))} characters) and\n"
             "Windows long paths are off. Either pick a shorter folder, e.g.\n"
             "    python training/setup_env.py --venv C:\\ff-venv\n"
             "or enable long paths once (PowerShell as administrator), then retry:\n"
             r"    New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem "
             "-Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--venv", type=Path, default=HERE / ".venv", help="virtual environment folder")
    p.add_argument("--yolox", type=Path, default=HERE / ".yolox", help="YOLOX checkout folder")
    p.add_argument("--torch", default="cpu",
                   help="PyTorch build: cpu (default), or a CUDA tag such as cu126, cu128 "
                        "(see pytorch.org); 'pypi' takes PyTorch's default PyPI build "
                        "(CUDA on Linux, CPU on Windows, Metal-capable on macOS)")
    p.add_argument("--force", action="store_true", help="reinstall packages even if present")
    args = p.parse_args()

    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10 or newer is needed (this is {sys.version.split()[0]}).")

    venv = args.venv.resolve()
    py = venv_python(venv)
    check_windows_path_length(venv)

    print(f"[1/4] Virtual environment: {venv}")
    if not py.exists():
        run([sys.executable, "-m", "venv", venv])
    run([py, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])

    print(f"[2/4] PyTorch ({args.torch})")
    have_torch = subprocess.run([str(py), "-c", "import torch"], capture_output=True).returncode == 0
    if have_torch and not args.force:
        print("  already installed (use --force to reinstall)")
    else:
        cmd = [py, "-m", "pip", "install", *TORCH_PACKAGES]
        if args.torch != "pypi":
            cmd += ["--index-url", f"https://download.pytorch.org/whl/{args.torch}"]
        run(cmd)

    print("[3/4] Other packages (requirements.txt)")
    run([py, "-m", "pip", "install", "--quiet", "-r", HERE / "requirements.txt"])

    print(f"[4/4] YOLOX {YOLOX_COMMIT[:10]} in {args.yolox}")
    yolox = args.yolox.resolve()
    if not (yolox / ".git").exists():
        run(["git", "clone", "--quiet", "--no-checkout", YOLOX_URL, yolox])
        # Skip demo/: not needed, and two of its files differ only in case, which makes
        # git warn on Windows and macOS.
        run(["git", "-C", yolox, "sparse-checkout", "set", "--no-cone", "/*", "!/demo/"])
    run(["git", "-C", yolox, "fetch", "--quiet", "origin", YOLOX_COMMIT])
    run(["git", "-C", yolox, "-c", "advice.detachedHead=false", "checkout", "--quiet", YOLOX_COMMIT])
    # Put the checkout on the environment's path (a .pth file) instead of pip-installing it:
    # YOLOX's setup.py compiles a C++ op on Linux/macOS, which is optional and often fails.
    pth = venv_site_packages(py) / "fruitfinder_yolox.pth"
    pth.write_text(str(yolox) + "\n", encoding="utf-8")

    check = ("import torch, torchvision, yolox, onnx, pycocotools; "
             "print(f'  torch {torch.__version__}, torchvision {torchvision.__version__}, '"
             "f'yolox {yolox.__version__}, onnx {onnx.__version__}'); "
             "print('  CUDA available:', torch.cuda.is_available())")
    run([py, "-c", check])
    print("\nDone. Next, the smoke test (builds nothing; needs the C++ build first):")
    print(f"  {py} {HERE / 'smoke_test.py'}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nFailed: {e}")
