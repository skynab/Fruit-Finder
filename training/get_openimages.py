#!/usr/bin/env python3
"""Download real fruit photos with boxes from Open Images V7, as a COCO dataset.

Open Images has 9 of Fruit-Finder's 10 classes (no blueberry). This reads Open Images'
own CSV files (streamed: the train box list is 2.2 GB and is never stored), picks images
per class, downloads them from the official public bucket, shrinks them, and writes

    OUT/<split>/images/*.jpg
    OUT/<split>/labels.json        COCO, categories named like Fruit-Finder's classes
    OUT/<split>/attribution.csv    author, license and source page of every image

ready for merge_coco.py (--train OUT/train/labels.json:OUT/train/images).

    python training/get_openimages.py --split validation --per-class 50       # quick look
    python training/get_openimages.py --split train --per-class 1500          # training set
    python training/get_openimages.py --split train --count-only              # what's there

Images whose labels would teach the detector something wrong are skipped:
  - a box of the generic class "Fruit" (it may be one of ours, unlabelled),
  - a box drawn around a group of fruit ("IsGroupOf"), except for grapes, where
    Fruit-Finder's class is the cluster,
  - drawings, paintings and other depictions,
  - images stored rotated (their boxes refer to the upright image),
  - images tagged (human-verified) as showing blueberries, which have no boxes in Open
    Images, or one of our fruit without boxes for it. Their ids go to
    blueberry_candidates.txt, for labelling blueberries yourself. This streams the image
    tag list (2.7 GB for train); --no-tag-check skips it.

Licenses: images are listed by Google as CC BY 2.0 (attribution required, kept in
attribution.csv); annotations are CC BY 4.0. Review before shipping weights trained on
them (THIRD_PARTY.md). Standard library only, except OpenCV (cv2) for resizing images;
run it with the training environment's Python (setup_env.py).
"""

import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://storage.googleapis.com/openimages"
BOXES = {"train": f"{BASE}/v6/oidv6-train-annotations-bbox.csv",
         "validation": f"{BASE}/v5/validation-annotations-bbox.csv",
         "test": f"{BASE}/v5/test-annotations-bbox.csv"}
IMAGE_INFO = {"train": f"{BASE}/2018_04/train/train-images-boxable-with-rotation.csv",
              "validation": f"{BASE}/2018_04/validation/validation-images-with-rotation.csv",
              "test": f"{BASE}/2018_04/test/test-images-with-rotation.csv"}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
# Human-verified image-level tags (thousands of classes, unlike the boxes).
IMAGE_TAGS = {"train": f"{BASE}/v7/oidv7-train-annotations-human-imagelabels.csv",
              "validation": f"{BASE}/v7/oidv7-val-annotations-human-imagelabels.csv",
              "test": f"{BASE}/v7/oidv7-test-annotations-human-imagelabels.csv"}
# Tagged blueberry (or look-alike) images have unboxed blueberries: training on them would
# teach the detector that blueberries are background. Skipped, and listed for own labelling.
BLUEBERRY_TAGS = {"/m/0ftbs": "Blueberry", "/m/01cz4w": "Bilberry", "/m/03j9j": "Huckleberry"}

# Open Images label ids (oidv7-class-descriptions-boxable.csv) -> Fruit-Finder class names.
CLASSES = {"/m/09qck": "banana", "/m/014j1m": "apple", "/m/0cyhj_": "orange",
           "/m/09k_b": "lemon", "/m/0388q": "grape", "/m/07fbm7": "strawberry",
           "/m/0fp6w": "pineapple", "/m/0kpqd": "watermelon", "/m/061_f": "pear"}
GENERIC_FRUIT = "/m/02xwb"
# Same order and ids as merge_coco.py / FruitClass (blueberry, id 6, has no Open Images class).
CATEGORY_IDS = {"banana": 1, "apple": 2, "orange": 3, "lemon": 4, "grape": 5, "strawberry": 7,
                "pineapple": 8, "watermelon": 9, "pear": 10}
USER_AGENT = "fruitfinder-dataset-tool/1.0"


def open_url(url, retries=4):
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}),
                                          timeout=60)
        except OSError:
            if attempt + 1 == retries:
                raise
            time.sleep(2 ** attempt)


def stream_csv(url, what):
    """Yield rows of a remote CSV as dicts without storing the file, with progress."""
    resp = open_url(url)
    total = int(resp.headers.get("Content-Length") or 0)
    counter = {"n": 0}

    class Counting(io.RawIOBase):
        def readable(self):
            return True

        def readinto(self, b):
            data = resp.read(len(b))
            b[:len(data)] = data
            counter["n"] += len(data)
            return len(data)

    text = io.TextIOWrapper(io.BufferedReader(Counting(), 1 << 20), encoding="utf-8", newline="")
    last = 0.0
    for row in csv.DictReader(text):
        yield row
        now = time.time()
        if now - last > 2.0 and total:
            print(f"\r  {what}: {counter['n'] / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)
            last = now
    if total:
        print(f"\r  {what}: {total / 1e6:7.0f} / {total / 1e6:.0f} MB")


def read_boxes(split, group_ok):
    """{image_id: [(class, xmin, ymin, xmax, ymax)]} for usable images, plus skip counts."""
    per_image, bad = {}, {}
    for r in stream_csv(BOXES[split], f"{split} boxes"):
        label = r["LabelName"]
        if label == GENERIC_FRUIT:
            bad[r["ImageID"]] = "generic 'Fruit' box"
            continue
        cls = CLASSES.get(label)
        if cls is None:
            continue
        if r["IsDepiction"] == "1":
            bad[r["ImageID"]] = "depiction"
            continue
        if r["IsGroupOf"] == "1" and cls not in group_ok:
            bad[r["ImageID"]] = "group box"
            continue
        per_image.setdefault(r["ImageID"], []).append(
            (cls, float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"])))
    skipped = {}
    for img, why in bad.items():
        if per_image.pop(img, None) is not None:
            skipped[why] = skipped.get(why, 0) + 1
    return per_image, skipped


def read_image_tags(split, candidates):
    """Image ids verified to show blueberries (or bilberries / huckleberries), and for the
    candidate images, which of our classes they are verified to show."""
    blue, tagged = set(), {}
    for r in stream_csv(IMAGE_TAGS[split], f"{split} image tags"):
        if r["Confidence"] not in ("1", "1.0"):
            continue
        label = r["LabelName"]
        if label in BLUEBERRY_TAGS:
            blue.add(r["ImageID"])
        elif label in CLASSES and r["ImageID"] in candidates:
            tagged.setdefault(r["ImageID"], set()).add(CLASSES[label])
    return blue, tagged


def read_image_info(split, wanted):
    """Attribution and rotation for the wanted image ids."""
    info = {}
    for r in stream_csv(IMAGE_INFO[split], f"{split} image list"):
        if r["ImageID"] in wanted:
            info[r["ImageID"]] = r
    return info


def choose(per_image, per_class, seed):
    """Pick images until every class has per_class images (or runs out); an image counts
    for every class in it. Rarest classes are served first."""
    by_class = {}
    for img, boxes in per_image.items():
        for cls in {b[0] for b in boxes}:
            by_class.setdefault(cls, []).append(img)
    rng = random.Random(seed)
    chosen, have = set(), {c: 0 for c in by_class}
    for cls in sorted(by_class, key=lambda c: len(by_class[c])):
        imgs = sorted(by_class[cls])
        rng.shuffle(imgs)
        for img in imgs:
            if have[cls] >= per_class:
                break
            if img in chosen:
                continue
            chosen.add(img)
            for c in {b[0] for b in per_image[img]}:
                have[c] += 1
    return chosen, have


def download(split, img_id, dst, max_side):
    import cv2
    import numpy as np
    if dst.exists():
        im = cv2.imread(str(dst))
        if im is not None:
            return im.shape[1], im.shape[0]
    data = open_url(IMAGE_URL.format(split=split, id=img_id)).read()
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    h, w = im.shape[:2]
    s = max_side / max(h, w)
    if s < 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return im.shape[1], im.shape[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/openimages"), help="output folder")
    p.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    p.add_argument("--per-class", type=int, default=200, help="images wanted per class")
    p.add_argument("--classes", default=",".join(CATEGORY_IDS),
                   help="comma-separated subset of: " + ", ".join(CATEGORY_IDS))
    p.add_argument("--group-ok", default="grape",
                   help="classes whose group boxes are kept (default: grape, a cluster)")
    p.add_argument("--max-side", type=int, default=1024, help="shrink images to this longest side")
    p.add_argument("--min-box", type=float, default=8.0, help="drop boxes smaller than this (px, after shrinking)")
    p.add_argument("--workers", type=int, default=16, help="parallel downloads")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--count-only", action="store_true", help="only report how many usable images exist")
    p.add_argument("--no-tag-check", action="store_true",
                   help="don't stream the image tag list (2.7 GB for train) that finds images "
                        "with unboxed blueberries or other unboxed fruit")
    args = p.parse_args()

    wanted_classes = {c.strip() for c in args.classes.split(",") if c.strip()}
    unknown = wanted_classes - set(CATEGORY_IDS)
    if unknown:
        sys.exit(f"Unknown classes: {', '.join(sorted(unknown))} (Open Images has no blueberry).")
    group_ok = {c.strip() for c in args.group_ok.split(",") if c.strip()}

    print(f"Reading the Open Images {args.split} box list (streamed, not stored)")
    per_image, skipped = read_boxes(args.split, group_ok)
    if not args.no_tag_check:
        blue, tagged = read_image_tags(args.split, set(per_image))
        n = sum(1 for i in blue if per_image.pop(i, None) is not None)
        if n:
            skipped["tagged blueberry"] = n
        # A fruit of ours that is tagged but not boxed would be learnt as background.
        unboxed = [i for i, tags in tagged.items()
                   if i in per_image and tags - {b[0] for b in per_image[i]}]
        for i in unboxed:
            del per_image[i]
        if unboxed:
            skipped["tagged fruit without boxes"] = len(unboxed)
        out_split = args.out / args.split
        out_split.mkdir(parents=True, exist_ok=True)
        (out_split / "blueberry_candidates.txt").write_text(
            "".join(IMAGE_URL.format(split=args.split, id=i) + "\n" for i in sorted(blue)), encoding="utf-8")
        print(f"  {len(blue)} images tagged blueberry/bilberry/huckleberry: skipped, listed in "
              f"{out_split / 'blueberry_candidates.txt'} (to label blueberries yourself)")
    per_image = {k: [b for b in v if b[0] in wanted_classes] for k, v in per_image.items()}
    per_image = {k: v for k, v in per_image.items() if v}
    counts = {}
    for boxes in per_image.values():
        for cls in {b[0] for b in boxes}:
            counts[cls] = counts.get(cls, 0) + 1
    print(f"Usable images: {len(per_image)}; skipped: "
          + (", ".join(f"{n} ({why})" for why, n in sorted(skipped.items())) or "none"))
    for cls in CATEGORY_IDS:
        if cls in wanted_classes:
            print(f"  {cls:<11} {counts.get(cls, 0):6d} images")
    if args.count_only:
        return

    chosen, _ = choose(per_image, args.per_class, args.seed)
    print(f"Chose {len(chosen)} images")
    info = read_image_info(args.split, chosen)
    rotated = {i for i in chosen if (info.get(i, {}).get("Rotation") or "0") not in ("0", "0.0", "")}
    missing_info = {i for i in chosen if i not in info}
    chosen -= rotated | missing_info
    if rotated or missing_info:
        print(f"  dropped {len(rotated)} rotated and {len(missing_info)} without image info")

    out = args.out / args.split
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    order = sorted(chosen)
    print(f"Downloading {len(order)} images to {img_dir} ({args.workers} at a time)")
    sizes, failed = {}, 0
    t0 = time.time()

    def job(img_id):
        try:
            return img_id, download(args.split, img_id, img_dir / f"{img_id}.jpg", args.max_side)
        except OSError:
            return img_id, None

    with ThreadPoolExecutor(args.workers) as pool:
        for k, (img_id, size) in enumerate(pool.map(job, order), 1):
            if size is None:
                failed += 1
            else:
                sizes[img_id] = size
            if k % 50 == 0 or k == len(order):
                print(f"\r  {k} / {len(order)}  ({time.time() - t0:.0f} s, {failed} failed)", end="", flush=True)
    print()

    images, annotations, attribution = [], [], []
    small = 0
    for n, img_id in enumerate(sorted(sizes), 1):
        w, h = sizes[img_id]
        images.append({"id": n, "file_name": f"{img_id}.jpg", "width": w, "height": h})
        for cls, x0, y0, x1, y1 in per_image[img_id]:
            bw, bh = (x1 - x0) * w, (y1 - y0) * h
            if min(bw, bh) < args.min_box:
                small += 1
                continue
            annotations.append({"id": len(annotations) + 1, "image_id": n,
                                "category_id": CATEGORY_IDS[cls],
                                "bbox": [round(x0 * w, 2), round(y0 * h, 2), round(bw, 2), round(bh, 2)],
                                "area": round(bw * bh, 1), "iscrowd": 0})
        r = info[img_id]
        attribution.append([img_id, r.get("Author", ""), r.get("License", ""),
                            r.get("OriginalLandingURL", ""), r.get("Title", "")])
    categories = [{"id": i, "name": c} for c, i in sorted(CATEGORY_IDS.items(), key=lambda kv: kv[1])]
    with open(out / "labels.json", "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations, "categories": categories,
                   "info": {"description": f"Open Images V7 {args.split}, fruit subset",
                            "license": "annotations CC BY 4.0; images see attribution.csv"}}, f)
    with open(out / "attribution.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "author", "license", "source_page", "title"])
        w.writerows(attribution)

    per_cls, img_cls = {}, {}
    for a in annotations:
        per_cls[a["category_id"]] = per_cls.get(a["category_id"], 0) + 1
        img_cls.setdefault(a["category_id"], set()).add(a["image_id"])
    print(f"Wrote {out / 'labels.json'}: {len(images)} images, {len(annotations)} boxes "
          f"({small} tiny boxes dropped)")
    for c, i in CATEGORY_IDS.items():
        if c in wanted_classes:
            print(f"  {c:<11} {len(img_cls.get(i, ())):5d} images  {per_cls.get(i, 0):6d} boxes")
    print(f"Use it with: python training/merge_coco.py OUT --{'val' if args.split != 'train' else 'train'} "
          f"{out / 'labels.json'}:{img_dir} ...")


if __name__ == "__main__":
    main()
