#!/usr/bin/env python3
"""End-to-end check of the training chain, on a tiny dataset (Windows, Linux, macOS).

    synthetic images (fruitfinder_dataset) -> merge_coco.py -> a few YOLOX training steps
    -> ONNX export (export_onnx.py) -> fruitfinder --detector=dnn: --eval

The trained model is useless (a few steps on a few hundred images); the point is to prove
that the data format, the experiment files, the class order and the ONNX format all fit
together before spending hours of GPU time. Takes a few minutes on a CPU.

Run it with the training environment's Python (see setup_env.py), after building the C++
project:

    training/.venv/Scripts/python training/smoke_test.py      # Windows
    training/.venv/bin/python training/smoke_test.py          # Linux / macOS

Without a GPU it trains with a short loop over YOLOX's own model, data loader and loss
(YOLOX's trainer needs CUDA). With --gpu it runs YOLOX's real trainer for one epoch.
Output goes to data/smoke/ (git-ignored).
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXE = ".exe" if os.name == "nt" else ""

# Build folders of the CMake presets, most common first.
BUILD_DIRS = ["build/vs/RelWithDebInfo", "build/vs/Release", "build/msvc-release",
              "build/linux-release", "build/macos-release", "build/vs/Debug",
              "build/msvc-debug", "build/linux-debug", "build/macos-debug"]


def step(n, total, text):
    print(f"\n[{n}/{total}] {text}", flush=True)


def run(cmd, **kw):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def find_build(build_dir):
    candidates = [Path(build_dir)] if build_dir else [ROOT / d for d in BUILD_DIRS]
    for d in candidates:
        if (d / f"fruitfinder{EXE}").exists() and (d / f"fruitfinder_dataset{EXE}").exists():
            return d.resolve()
    where = build_dir or ", ".join(BUILD_DIRS)
    sys.exit(f"fruitfinder and fruitfinder_dataset not found in {where}. Build the C++ project "
             "first (README: tools\\run.cmd on Windows, or the cmake presets), or pass --build-dir.")


def check_environment():
    missing = []
    for mod in ("torch", "yolox", "onnx", "pycocotools", "cv2"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit(f"Missing Python packages: {', '.join(missing)}.\nRun this script with the training "
                 "environment's Python; create it with: python training/setup_env.py")


def yolox_dir():
    import yolox
    d = Path(yolox.__file__).resolve().parent.parent
    if not (d / "tools" / "train.py").exists():
        sys.exit(f"YOLOX's tools/ folder not found next to {d / 'yolox'}: use the checkout made by "
                 "setup_env.py (a pip-installed YOLOX has no tools/).")
    return d


def train_cpu(exp_file, data_dir, out_ckpt, iters, batch):
    """A few training steps with YOLOX's own model, data loader, optimizer and loss, on CPU."""
    import torch
    from yolox.exp import get_exp

    os.environ["FRUIT_DATA"] = str(data_dir)
    exp = get_exp(str(exp_file))
    exp.data_num_workers = 0          # no worker processes: simplest and portable
    warnings.filterwarnings("ignore", message=".*pin_memory.*")      # CPU: nothing to pin
    warnings.filterwarnings("ignore", message=".*torch.cuda.amp.*")  # YOLOX's old API name
    torch.manual_seed(0)
    model = exp.get_model()
    model.train()
    loader = exp.get_data_loader(batch_size=batch, is_distributed=False, no_aug=False)
    optimizer = exp.get_optimizer(batch)
    for g in optimizer.param_groups:  # YOLOX ramps the rate up in its trainer; use a fixed one
        g["lr"] = exp.basic_lr_per_img * batch

    losses = []
    t0 = time.time()
    it = iter(loader)
    for i in range(iters):
        inps, targets = next(it)[:2]
        out = model(inps.float(), targets.float())
        loss = out["total_loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == iters:
            print(f"  step {i + 1:3d}/{iters}  loss {losses[-1]:7.3f}  ({time.time() - t0:.0f} s)",
                  flush=True)
    if not all(map(lambda v: v == v and v < 1e6, losses)):
        sys.exit("Training diverged (NaN or huge loss).")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, out_ckpt)
    first = sum(losses[:5]) / min(5, len(losses))
    last = sum(losses[-5:]) / min(5, len(losses))
    print(f"  mean loss, first 5 steps {first:.3f} -> last 5 steps {last:.3f}")
    return first, last


def train_gpu(yolox, exp_file, data_dir, work, batch):
    """One epoch with YOLOX's real trainer (needs CUDA)."""
    env = dict(os.environ, FRUIT_DATA=str(data_dir))
    run([sys.executable, yolox / "tools" / "train.py", "-f", exp_file, "-d", "1", "-b", batch,
         "--fp16", "max_epoch", "1", "no_aug_epochs", "0", "warmup_epochs", "0",
         "eval_interval", "1", "data_num_workers", "2"], cwd=work, env=env)
    name = exp_file.stem
    ckpt = work / "YOLOX_outputs" / name / "latest_ckpt.pth"
    if not ckpt.exists():
        sys.exit(f"Training finished but {ckpt} is missing.")
    return ckpt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-dir", help="folder with fruitfinder and fruitfinder_dataset (default: search build/)")
    p.add_argument("--work", type=Path, default=ROOT / "data" / "smoke", help="output folder (default data/smoke)")
    p.add_argument("--model", choices=["tiny", "s"], default="tiny", help="experiment: fruit_yolox_tiny (default) or _s")
    p.add_argument("--count", type=int, default=240, help="synthetic images to generate")
    p.add_argument("--iters", type=int, default=30, help="training steps (CPU mode)")
    p.add_argument("--batch", type=int, default=4, help="batch size")
    p.add_argument("--gpu", action="store_true", help="use YOLOX's trainer for one epoch (needs CUDA)")
    p.add_argument("--keep", action="store_true", help="keep the previous output folder")
    args = p.parse_args()

    total = 5
    check_environment()
    build = find_build(args.build_dir)
    yolox = yolox_dir()
    exp_file = HERE / "exps" / f"fruit_yolox_{args.model}.py"
    model_cfg = ROOT / "config" / "models" / f"fruit_yolox_{args.model}.yaml"
    work = args.work.resolve()
    if work.exists() and not args.keep:
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    print(f"Build: {build}\nYOLOX: {yolox}\nOutput: {work}")
    t_start = time.time()

    step(1, total, f"Synthetic dataset ({args.count} images)")
    synth = work / "synth"
    run([build / f"fruitfinder_dataset{EXE}", f"--out={synth}", f"--count={args.count}", "--val=0.2",
         "--seed=1", "--preview=4"])

    step(2, total, "Merge into one COCO dataset (merge_coco.py)")
    merged = work / "merged"
    ann = synth / "annotations"
    run([sys.executable, HERE / "merge_coco.py", merged,
         "--train", f"{ann / 'instances_train2017.json'}:{synth / 'train2017'}",
         "--val", f"{ann / 'instances_val2017.json'}:{synth / 'val2017'}", "--link"])

    if args.gpu:
        step(3, total, "Train one epoch with YOLOX's trainer (GPU)")
        ckpt = train_gpu(yolox, exp_file, merged, work, args.batch)
    else:
        step(3, total, f"Train {args.iters} steps on the CPU")
        ckpt = work / "fruit_smoke.pth"
        train_cpu(exp_file, merged, ckpt, args.iters, args.batch)

    step(4, total, "Export to ONNX (export_onnx.py)")
    onnx_path = work / f"fruit_smoke_{args.model}.onnx"
    run([sys.executable, HERE / "export_onnx.py", "--exp", exp_file, "--ckpt", ckpt, "--out", onnx_path])
    if not onnx_path.exists():
        sys.exit(f"Export finished but {onnx_path} is missing.")
    # Same runtime settings as the shipped config, pointing at the smoke model.
    cfg_text = model_cfg.read_text(encoding="utf-8")
    cfg_text = re.sub(r"(?m)^model:.*$", f"model: {onnx_path.name}", cfg_text)
    cfg = work / f"fruit_smoke_{args.model}.yaml"
    cfg.write_text(cfg_text, encoding="utf-8")

    step(5, total, "Run fruitfinder with the exported model")
    res = run([build / f"fruitfinder{EXE}", f"--detector=dnn:{cfg}",
               "--source=synthetic:config/scenes/fruit_mix.yaml", "--eval", "--headless",
               "--frames=30", "--speed=0"], cwd=ROOT, capture_output=True, text=True)
    output = res.stdout + res.stderr
    keep = ("Processed", "Average detector time", "Detection evaluation", "  class", "  all")
    print("\n".join("  | " + l for l in output.splitlines() if l.startswith(keep)))
    if "Average detector time" not in output or "Detection evaluation" not in output:
        print(output)
        sys.exit("fruitfinder ran but did not report detector time and evaluation.")

    print(f"\nSmoke test passed in {time.time() - t_start:.0f} s. The model is untrained; this only "
          "shows the chain works.\nReal training: see training/README.md.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        if getattr(e, "stdout", None) or getattr(e, "stderr", None):
            print((e.stdout or "") + (e.stderr or ""))
        sys.exit(f"\nFailed: {e}")
