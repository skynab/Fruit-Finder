#!/usr/bin/env python3
"""Merge COCO-format detection datasets into one Fruit-Finder training set.

Every input category is mapped to the 10 Fruit-Finder classes by name (case-insensitive,
simple plurals accepted, e.g. "Banana", "grapes"); other categories are dropped. Images are
copied (or hard-linked with --link) into the YOLOX/COCO 2017 layout:

    OUT/train2017/  OUT/val2017/  OUT/annotations/instances_{train,val}2017.json

Usage:
    python merge_coco.py OUT --train A/annotations/instances_train2017.json:A/train2017 \\
                             --train B/labels.json:B/data \\
                             --val   A/annotations/instances_val2017.json:A/val2017

Only the Python standard library is used.
"""

import argparse
import json
import os
import shutil
import sys

# Must match FruitClass order in include/fruitfinder/detection/fruit.hpp (ids 1..10).
CLASSES = ["banana", "apple", "orange", "lemon", "grape", "blueberry", "strawberry",
           "pineapple", "watermelon", "pear"]
PLURALS = {"bananas": "banana", "apples": "apple", "oranges": "orange", "lemons": "lemon",
           "grapes": "grape", "blueberries": "blueberry", "strawberries": "strawberry",
           "pineapples": "pineapple", "watermelons": "watermelon", "pears": "pear"}


def fruit_id(name):
    """Fruit-Finder category id (1..10) for a category name, or None."""
    n = name.strip().lower()
    n = PLURALS.get(n, n)
    return CLASSES.index(n) + 1 if n in CLASSES else None


def merge(sources, out_dir, split, link):
    """sources: list of (annotation json path, image folder). Returns (images, boxes)."""
    img_out = os.path.join(out_dir, split + "2017")
    os.makedirs(img_out, exist_ok=True)
    images, annotations = [], []
    next_img, next_ann = 1, 1
    for k, (ann_path, img_dir) in enumerate(sources):
        with open(ann_path, encoding="utf-8") as f:
            coco = json.load(f)
        cat_map = {c["id"]: fruit_id(c["name"]) for c in coco.get("categories", [])}
        dropped = sorted({c["name"] for c in coco.get("categories", []) if fruit_id(c["name"]) is None})
        if dropped:
            print(f"  {ann_path}: ignoring non-fruit categories: {', '.join(dropped[:10])}"
                  + (" ..." if len(dropped) > 10 else ""))
        by_image = {}
        for a in coco.get("annotations", []):
            cid = cat_map.get(a["category_id"])
            if cid is not None and not a.get("iscrowd", 0):
                by_image.setdefault(a["image_id"], []).append((cid, a["bbox"]))
        for img in coco.get("images", []):
            boxes = by_image.get(img["id"], [])
            src = os.path.join(img_dir, img["file_name"])
            if not os.path.exists(src):
                print(f"  missing image, skipped: {src}", file=sys.stderr)
                continue
            ext = os.path.splitext(img["file_name"])[1] or ".jpg"
            name = f"s{k}_{next_img:07d}{ext}"
            dst = os.path.join(img_out, name)
            if os.path.lexists(dst):  # re-run into the same folder: replace the old file
                os.remove(dst)
            if link:
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            else:
                shutil.copy2(src, dst)
            images.append({"id": next_img, "file_name": name,
                           "width": img["width"], "height": img["height"]})
            for cid, (x, y, w, h) in boxes:
                annotations.append({"id": next_ann, "image_id": next_img, "category_id": cid,
                                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
                next_ann += 1
            next_img += 1
    os.makedirs(os.path.join(out_dir, "annotations"), exist_ok=True)
    out = {"info": {"description": "Fruit-Finder merged dataset"}, "licenses": [],
           "images": images, "annotations": annotations,
           "categories": [{"id": i + 1, "name": n, "supercategory": "fruit"}
                          for i, n in enumerate(CLASSES)]}
    with open(os.path.join(out_dir, "annotations", f"instances_{split}2017.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f)
    return len(images), len(annotations)


def parse_source(text):
    # Split at the colon that ends the .json path; both paths may hold Windows drive letters
    # (C:\data\a.json:C:\data\images).
    for i in range(len(text) - 1, 0, -1):
        if text[i] == ":" and text[:i].lower().endswith(".json") and text[i + 1:]:
            return text[:i], text[i + 1:]
    raise argparse.ArgumentTypeError(f"expected ANNOTATIONS.json:IMAGE_DIR, got {text!r}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="output dataset folder")
    p.add_argument("--train", action="append", type=parse_source, default=[],
                   metavar="ANN.json:IMAGES", help="training source (repeatable)")
    p.add_argument("--val", action="append", type=parse_source, default=[],
                   metavar="ANN.json:IMAGES", help="validation source (repeatable)")
    p.add_argument("--link", action="store_true", help="hard-link images instead of copying")
    args = p.parse_args(argv)
    if not args.train:
        p.error("at least one --train source is needed")
    for split, sources in (("train", args.train), ("val", args.val)):
        if sources:
            n_img, n_box = merge(sources, args.out, split, args.link)
            print(f"{split}: {n_img} images, {n_box} boxes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
