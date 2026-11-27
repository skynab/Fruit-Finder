#!/usr/bin/env python3
"""Short training of a Fruit-Finder YOLOX experiment on the CPU, with COCO mAP per class.

YOLOX's trainer and evaluator need CUDA. This uses YOLOX's own model, data loader
(mosaic etc.), loss and post-processing on the CPU, with EMA weights, warmup + cosine
learning rate, a final stretch without mosaic, and pycocotools for the evaluation (on the
dataset's val split). Good for checking a dataset before spending GPU time, and with
--eval-only for measuring any checkpoint (also GPU-trained ones) on real images.

    # 3000 steps from the COCO-pretrained weights (YOLOX-Tiny: ~1.8 s/step on 4 cores)
    training/.venv/Scripts/python training/train_cpu.py --exp training/exps/fruit_yolox_tiny.py \\
        --data data/oi_cpu --out data/oi_cpu_run --init training/.yolox/yolox_tiny.pth
    # per-class accuracy of a checkpoint on the val split
    training/.venv/Scripts/python training/train_cpu.py --exp training/exps/fruit_yolox_tiny.py \\
        --data data/oi_cpu --out data/oi_cpu_run --init data/oi_cpu_run/last.pth --eval-only

--data is a COCO 2017-layout folder (merge_coco.py output). Writes last.pth (EMA weights,
loadable by export_onnx.py) and log.jsonl to --out.

Grayscale: the experiments turn a share of the training images grey (exp.gray_prob, see
exps/fruit_aug.py; --gray-prob overrides it). --gray-val adds a second validation set, e.g.
the same photos converted to grey, so each evaluation reports colour and grey accuracy;
best.pth then keeps the checkpoint with the best mean of the two mAPs.

Quarter turns: likewise a share of the training images is turned by 90, 180 or 270 degrees
(exp.rot_prob; --rot-prob overrides it). --rot-val adds the val photos turned (e.g. upside
down, from make_rotated_val.py); it may be given more than once, and best.pth then keeps the
best mean mAP over the val split and every extra one.
"""
import argparse
import contextlib
import io
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path


def evaluate(model, exp, batch, max_images=0, data_dir=None):
    import numpy as np
    import torch
    from pycocotools.cocoeval import COCOeval
    from yolox.utils import postprocess, xyxy2xywh

    saved_dir = exp.data_dir
    if data_dir:
        exp.data_dir = str(data_dir)
    try:
        loader = exp.get_eval_loader(batch_size=batch, is_distributed=False)
    finally:
        exp.data_dir = saved_dir
    ds = loader.dataset
    model.eval()
    dets, n, t0 = [], 0, time.time()
    with torch.no_grad():
        for imgs, _, info_imgs, ids in loader:
            outs = postprocess(model(imgs.float()), exp.num_classes, exp.test_conf, exp.nmsthre)
            for out, h, w, img_id in zip(outs, info_imgs[0], info_imgs[1], ids):
                if out is None:
                    continue
                scale = min(exp.test_size[0] / float(h), exp.test_size[1] / float(w))
                boxes = xyxy2xywh(out[:, :4] / scale)
                scores = out[:, 4] * out[:, 5]
                for b, s, c in zip(boxes.tolist(), scores.tolist(), out[:, 6].tolist()):
                    dets.append({"image_id": int(img_id), "category_id": ds.class_ids[int(c)],
                                 "bbox": b, "score": s})
            n += imgs.shape[0]
            if max_images and n >= max_images:
                break
    model.train()
    secs = time.time() - t0
    if not dets:
        return {"mAP": 0.0, "AP50": 0.0, "per_class": {}, "dets": 0, "secs": secs}
    gt = ds.coco
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        if max_images:
            ev.params.imgIds = sorted({d["image_id"] for d in dets})
        ev.evaluate(); ev.accumulate(); ev.summarize()
    prec = ev.eval["precision"]  # [T, R, K, A, M]
    per_class = {}
    for k, cat_id in enumerate(ev.params.catIds):
        p = prec[0, :, k, 0, -1]
        p = p[p > -1]
        if p.size:
            per_class[gt.cats[int(cat_id)]["name"]] = float(np.mean(p))
    return {"mAP": float(ev.stats[0]), "AP50": float(ev.stats[1]), "per_class": per_class,
            "dets": len(dets), "secs": secs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", required=True)
    p.add_argument("--data", required=True, help="COCO 2017-layout folder (FRUIT_DATA)")
    p.add_argument("--out", required=True, type=Path, help="output folder")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr-per-img", type=float, default=0.01 / 64)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-images", type=int, default=0, help="evaluate on the first N only (0 = all)")
    p.add_argument("--no-aug-frac", type=float, default=0.15, help="final fraction without mosaic")
    p.add_argument("--init", help="checkpoint to start from (shape-mismatched layers skipped)")
    p.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads (0 = default)")
    p.add_argument("--eval-only", action="store_true", help="evaluate --init on the val split and exit")
    p.add_argument("--gray-prob", type=float, help="share of training images made grey "
                   "(default: the experiment's gray_prob)")
    p.add_argument("--gray-val", type=Path, help="second COCO folder whose val split is also "
                   "evaluated (e.g. grey copies of the val photos)")
    p.add_argument("--rot-prob", type=float, help="share of training images turned by 90, 180 "
                   "or 270 degrees (default: the experiment's rot_prob)")
    p.add_argument("--rot-val", type=Path, action="append", default=[],
                   help="COCO folder whose val split is also evaluated, e.g. the val photos "
                   "turned upside down (make_rotated_val.py); may be given more than once")
    p.add_argument("--keep-awake", action="store_true",
                   help="Windows: keep the PC from idle-sleeping while this runs (released on exit)")
    args = p.parse_args()

    import torch
    from yolox.exp import get_exp
    from yolox.utils import ModelEMA
    from yolox.utils.checkpoint import load_ckpt

    if args.keep_awake and os.name == "nt":
        import ctypes  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep until this process ends
        if ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001):
            print("Keeping the PC awake until training ends", flush=True)
    os.environ["FRUIT_DATA"] = str(Path(args.data).resolve())
    warnings.filterwarnings("ignore", message=".*pin_memory.*")
    warnings.filterwarnings("ignore", message=".*torch.cuda.amp.*")
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "log.jsonl", "a", encoding="utf-8")

    exp = get_exp(args.exp)
    exp.data_num_workers = 0
    if args.gray_prob is not None:
        exp.gray_prob = args.gray_prob
    if args.rot_prob is not None:
        exp.rot_prob = args.rot_prob
    # Extra val splits: (label, folder, log key). The first is the original grey one.
    extra_val = ([("grey", args.gray_val, "eval_gray")] if args.gray_val else []) + [
        (f"rot:{d.name}", d, f"eval_rot_{d.name}") for d in args.rot_val]
    model = exp.get_model()
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=True)
        load_ckpt(model, ck.get("model", ck))
        print(f"Initialised from {args.init}", flush=True)
    if args.eval_only:
        if not args.init:
            sys.exit("--eval-only needs --init CHECKPOINT")
        sets = [("colour" if extra_val else "val", None)] + [(lb, d) for lb, d, _ in extra_val]
        for label, d in sets:
            r = evaluate(model, exp, args.batch, args.eval_images, d)
            print(f"{label}: mAP {r['mAP']:.3f}  AP50 {r['AP50']:.3f}  "
                  f"({r['dets']} dets, {r['secs']:.0f} s)")
            for k, v in r["per_class"].items():
                print(f"  {k:12s} AP50 {v:.3f}")
        return
    model.train()
    loader = exp.get_data_loader(batch_size=args.batch, is_distributed=False, no_aug=False)
    optimizer = exp.get_optimizer(args.batch)
    ema = ModelEMA(model, 0.9998)
    base_lr = args.lr_per_img * args.batch
    no_aug_at = int(args.steps * (1 - args.no_aug_frac))

    def lr_at(i):
        if i < args.warmup:
            return base_lr * ((i + 1) / args.warmup) ** 2
        f = (i - args.warmup) / max(1, args.steps - args.warmup)
        return 0.05 * base_lr + 0.95 * base_lr * 0.5 * (1 + math.cos(math.pi * f))

    print(f"{len(loader.dataset)} train images, batch {args.batch}, {args.steps} steps, "
          f"lr {base_lr:.5f}, grey share {getattr(exp, 'gray_prob', 0.0):.2f}, "
          f"quarter-turn share {getattr(exp, 'rot_prob', 0.0):.2f}, "
          f"threads {torch.get_num_threads()}", flush=True)
    t0, it, window, best = time.time(), iter(loader), [], -1.0
    for i in range(args.steps):
        if i == no_aug_at:
            print("  mosaic off, L1 loss on", flush=True)
            loader.close_mosaic()
            model.head.use_l1 = True
            it = iter(loader)
        for g in optimizer.param_groups:
            g["lr"] = lr_at(i)
        inps, targets = next(it)[:2]
        out = model(inps.float(), targets.float())
        loss = out["total_loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema.update(model)
        v = float(loss.detach())
        if not (v == v and v < 1e6):
            sys.exit(f"Diverged at step {i + 1}: loss {v}")
        window.append(v)
        if (i + 1) % 50 == 0 or i == 0:
            el = time.time() - t0
            mean = sum(window) / len(window)
            print(f"  step {i + 1:5d}/{args.steps}  loss {mean:7.3f}  lr {lr_at(i):.5f}  "
                  f"{el / (i + 1):.2f} s/step  eta {(args.steps - i - 1) * el / (i + 1) / 60:.0f} min",
                  flush=True)
            log.write(json.dumps({"step": i + 1, "loss": mean, "t": el}) + "\n"); log.flush()
            window = []
        last = i + 1 == args.steps
        if last or (args.eval_every and (i + 1) % args.eval_every == 0):
            torch.save({"model": ema.ema.state_dict(), "step": i + 1}, args.out / "last.pth")
            try:
                r = evaluate(ema.ema, exp, args.batch, args.eval_images)
                rx = [evaluate(ema.ema, exp, args.batch, args.eval_images, d)
                      for _, d, _ in extra_val]
            except Exception:
                import traceback
                traceback.print_exc()
                model.train()
                continue
            for label, res in [("", r)] + [(lb + " ", x) for (lb, _, _), x in zip(extra_val, rx)]:
                pc = "  ".join(f"{k} {v:.2f}" for k, v in res["per_class"].items())
                print(f"  EVAL {label}step {i + 1}: mAP {res['mAP']:.3f}  AP50 {res['AP50']:.3f}  "
                      f"({res['dets']} dets, {res['secs']:.0f} s)\n    AP50 per class: {pc}",
                      flush=True)
            entry = {"step": i + 1, "eval": r}
            for (_, _, key), x in zip(extra_val, rx):
                entry[key] = x
            log.write(json.dumps(entry) + "\n"); log.flush()
            score = (r["mAP"] + sum(x["mAP"] for x in rx)) / (1 + len(rx))
            if score > best:
                best = score
                torch.save({"model": ema.ema.state_dict(), "step": i + 1}, args.out / "best.pth")
                print(f"    best so far (score {score:.3f}): {args.out / 'best.pth'}", flush=True)
    print(f"Done in {(time.time() - t0) / 60:.1f} min; weights in {args.out / 'last.pth'}")


if __name__ == "__main__":
    main()
